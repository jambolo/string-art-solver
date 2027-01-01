//! Pin and line layouts.

use crate::raster::{Canvas, Segment};
use std::f64::consts::TAU;

/// A position in pixels, where integer coordinates are pixel centers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Point {
    pub x: f64,
    pub y: f64,
}

/// Returns `count` pins evenly spaced around the largest ellipse that fits the canvas.
pub fn ellipse_pins(canvas: Canvas, count: usize) -> Vec<Point> {
    let rx = f64::from(canvas.width() - 1) / 2.0;
    let ry = f64::from(canvas.height() - 1) / 2.0;
    (0..count)
        .map(|i| {
            let (sin, cos) = (TAU * i as f64 / count as f64).sin_cos();
            Point {
                x: rx + rx * cos,
                y: ry + ry * sin,
            }
        })
        .collect()
}

/// Returns every unordered pair of pins. The order matches [`segments`].
pub fn pairs(pin_count: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..pin_count).flat_map(move |a| (a + 1..pin_count).map(move |b| (a, b)))
}

/// Returns the line between every unordered pair of pins. The order matches [`pairs`].
pub fn segments(canvas: Canvas, pins: &[Point]) -> Vec<Segment> {
    pairs(pins.len())
        .map(|(a, b)| Segment::new(canvas, pins[a], pins[b]))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pins_are_inside_the_canvas() {
        let canvas = Canvas::new(31, 17);
        for p in ellipse_pins(canvas, 100) {
            assert!((0.0..=30.0).contains(&p.x) && (0.0..=16.0).contains(&p.y));
        }
    }

    #[test]
    fn pairs_are_unique_and_match_segments() {
        let canvas = Canvas::new(16, 16);
        let all: Vec<_> = pairs(10).collect();
        assert_eq!(all.len(), 45);
        assert!(all.iter().all(|(a, b)| a < b));
        assert!(all.is_sorted());
        let pins = ellipse_pins(canvas, 10);
        let lines = segments(canvas, &pins);
        assert_eq!(lines.len(), 45);
        assert_eq!(lines[44], Segment::new(canvas, pins[8], pins[9]));
    }
}
