//! Anti-aliased line rasterization.
//!
//! A line covers two adjacent pixels at each step along its major axis, with weights that sum to 1 (Xiaolin Wu).
//! Positions are 16.16 fixed point, so every evaluator visits the same pixels with the same weights.

use crate::geometry::Point;

const ONE: i32 = 1 << 16;
const Y_MAJOR: u32 = 1 << 31;

/// The dimensions of the image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Canvas {
    width: u32,
    height: u32,
}

impl Canvas {
    /// The largest supported width and height.
    pub const MAX_SIDE: u32 = 1 << 15;

    /// # Panics
    /// Panics if either dimension is 0 or greater than [`Self::MAX_SIDE`].
    pub fn new(width: u32, height: u32) -> Self {
        let valid = 1..=Self::MAX_SIDE;
        assert!(
            valid.contains(&width) && valid.contains(&height),
            "invalid canvas size {width}x{height}"
        );
        Self { width, height }
    }

    pub fn width(self) -> u32 {
        self.width
    }

    pub fn height(self) -> u32 {
        self.height
    }

    pub fn pixel_count(self) -> usize {
        self.width as usize * self.height as usize
    }
}

/// A rasterizable line. The layout is shared with the GPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "gpu", derive(bytemuck::Pod, bytemuck::Zeroable))]
#[repr(C)]
pub struct Segment {
    /// Bit 31: y is the major axis. Bits 16-30: first major coordinate. Bits 0-15: number of steps.
    span: u32,
    /// Minor coordinate at the first step, 16.16 fixed point.
    start: i32,
    /// Change in the minor coordinate per step, 16.16 fixed point.
    slope: i32,
}

impl Segment {
    /// # Panics
    /// Panics if an endpoint is outside the canvas.
    pub fn new(canvas: Canvas, a: Point, b: Point) -> Self {
        let (max_x, max_y) = (f64::from(canvas.width - 1), f64::from(canvas.height - 1));
        for p in [a, b] {
            assert!(
                (0.0..=max_x).contains(&p.x) && (0.0..=max_y).contains(&p.y),
                "endpoint {p:?} is outside the canvas"
            );
        }
        let y_major = (b.y - a.y).abs() > (b.x - a.x).abs();
        let split = |p: Point| if y_major { (p.y, p.x) } else { (p.x, p.y) };
        let (mut from, mut to) = (split(a), split(b));
        if from.0 > to.0 {
            std::mem::swap(&mut from, &mut to);
        }
        let length = to.0 - from.0;
        let slope = if length > 0.0 {
            (to.1 - from.1) / length
        } else {
            0.0
        };
        let first = from.0.round();
        let steps = (to.0.round() - first) as u32 + 1;
        let start = from.1 + slope * (first - from.0);
        let fixed = |v: f64| (v * f64::from(ONE)).round() as i32;
        Self {
            span: if y_major { Y_MAJOR } else { 0 } | (first as u32) << 16 | steps,
            start: fixed(start),
            slope: fixed(slope),
        }
    }

    /// Returns the index and coverage of each pixel that the line touches. Each index occurs once.
    pub fn pixels(self, canvas: Canvas) -> impl Iterator<Item = (usize, f32)> {
        let width = canvas.width as usize;
        let (major_stride, minor_stride, minor_size) = if self.span & Y_MAJOR != 0 {
            (width, 1, canvas.width)
        } else {
            (1, width, canvas.height)
        };
        let first = (self.span >> 16 & 0x7fff) as usize;
        let steps = (self.span & 0xffff) as i32;
        let max = (minor_size as i32 - 1) * ONE;
        (0..steps).flat_map(move |i| {
            let minor = (self.start + i * self.slope).clamp(0, max);
            let index = (first + i as usize) * major_stride + (minor >> 16) as usize * minor_stride;
            let far = (minor & (ONE - 1)) as f32 / ONE as f32;
            [(index, 1.0 - far), (index + minor_stride, far)]
                .into_iter()
                .filter(|&(_, coverage)| coverage > 0.0)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::{ellipse_pins, segments};
    use std::collections::HashSet;

    fn line(canvas: Canvas, a: (f64, f64), b: (f64, f64)) -> Vec<(usize, f32)> {
        let point = |(x, y)| Point { x, y };
        Segment::new(canvas, point(a), point(b))
            .pixels(canvas)
            .collect()
    }

    #[test]
    fn axis_aligned_and_diagonal_lines_are_exact() {
        let canvas = Canvas::new(4, 3);
        assert_eq!(
            line(canvas, (0.0, 2.0), (3.0, 2.0)),
            [(8, 1.0), (9, 1.0), (10, 1.0), (11, 1.0)]
        );
        assert_eq!(
            line(canvas, (3.0, 2.0), (3.0, 0.0)),
            [(3, 1.0), (7, 1.0), (11, 1.0)]
        );
        assert_eq!(
            line(canvas, (2.0, 2.0), (0.0, 0.0)),
            [(0, 1.0), (5, 1.0), (10, 1.0)]
        );
    }

    #[test]
    fn coverage_is_split_between_neighbors() {
        let canvas = Canvas::new(3, 2);
        assert_eq!(
            line(canvas, (0.0, 0.0), (2.0, 1.0)),
            [(0, 1.0), (1, 0.5), (4, 0.5), (5, 1.0)]
        );
    }

    #[test]
    fn a_point_covers_its_pixel() {
        assert_eq!(line(Canvas::new(3, 3), (1.0, 1.0), (1.0, 1.0)), [(4, 1.0)]);
    }

    #[test]
    fn pixels_are_valid_and_unique() {
        for canvas in [Canvas::new(1, 1), Canvas::new(37, 64), Canvas::new(50, 9)] {
            for segment in segments(canvas, &ellipse_pins(canvas, 60)) {
                let pixels: Vec<_> = segment.pixels(canvas).collect();
                let unique: HashSet<_> = pixels.iter().map(|p| p.0).collect();
                assert_eq!(unique.len(), pixels.len());
                assert!(
                    pixels
                        .iter()
                        .all(|&(i, c)| i < canvas.pixel_count() && c > 0.0 && c <= 1.0)
                );
            }
        }
    }

    #[test]
    fn the_largest_canvas_does_not_overflow() {
        let canvas = Canvas::new(Canvas::MAX_SIDE, Canvas::MAX_SIDE);
        let max = f64::from(Canvas::MAX_SIDE - 1);
        let pixels = line(canvas, (0.0, max), (max, 0.3));
        assert!(pixels.iter().all(|p| p.0 < canvas.pixel_count()));
        let total: f32 = pixels.iter().map(|p| p.1).sum();
        assert!((total - Canvas::MAX_SIDE as f32).abs() < 1.0);
    }
}
