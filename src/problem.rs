//! The problem definition.

use crate::raster::{Canvas, Segment};

/// An instance of `min ‖αCx − y‖²`.
#[derive(Clone, Debug)]
pub struct Problem {
    canvas: Canvas,
    target: Vec<f32>,
    segments: Vec<Segment>,
    alpha: f32,
}

impl Problem {
    /// The largest supported number of lines.
    pub const MAX_LINES: usize = 1 << 31;

    /// - `target`: `y`, row-major. 0 is no line and 1 is full intensity.
    /// - `segments`: the candidate lines, all created for `canvas`.
    /// - `alpha`: the intensity that a line adds to a pixel that it fully covers.
    ///
    /// # Panics
    /// Panics if the target does not match the canvas, a target value is outside [0, 1], `alpha` is outside (0, 1], or
    /// there are more than [`Self::MAX_LINES`] lines.
    pub fn new(canvas: Canvas, target: Vec<f32>, segments: Vec<Segment>, alpha: f32) -> Self {
        assert_eq!(
            target.len(),
            canvas.pixel_count(),
            "target size does not match the canvas"
        );
        assert!(
            target.iter().all(|v| (0.0..=1.0).contains(v)),
            "target values must be in [0, 1]"
        );
        assert!(alpha > 0.0 && alpha <= 1.0, "alpha must be in (0, 1]");
        assert!(segments.len() <= Self::MAX_LINES, "too many lines");
        Self {
            canvas,
            target,
            segments,
            alpha,
        }
    }

    pub fn canvas(&self) -> Canvas {
        self.canvas
    }

    pub fn target(&self) -> &[f32] {
        &self.target
    }

    pub fn segments(&self) -> &[Segment] {
        &self.segments
    }

    pub fn alpha(&self) -> f32 {
        self.alpha
    }

    /// Returns `B = αCx`, where `lines` are the indexes of the drawn lines.
    pub fn render(&self, lines: &[u32]) -> Vec<f32> {
        let mut image = vec![0.0; self.canvas.pixel_count()];
        for &line in lines {
            for (pixel, coverage) in self.segments[line as usize].pixels(self.canvas) {
                image[pixel] += self.alpha * coverage;
            }
        }
        image
    }

    /// Returns `‖B − y‖²`.
    pub fn cost(&self, image: &[f32]) -> f64 {
        assert_eq!(
            image.len(),
            self.target.len(),
            "image size does not match the canvas"
        );
        image
            .iter()
            .zip(&self.target)
            .map(|(&b, &y)| (f64::from(b) - f64::from(y)).powi(2))
            .sum()
    }
}
