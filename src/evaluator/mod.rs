//! Evaluation of the cost of flipping lines.

mod cpu;
#[cfg(feature = "gpu")]
mod gpu;

pub use cpu::CpuEvaluator;
#[cfg(feature = "gpu")]
pub use gpu::{GpuError, GpuEvaluator};

const REMOVE: u32 = 1 << 31;

/// A change to one line: drawing it or removing it. The layout is shared with the GPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "gpu", derive(bytemuck::Pod, bytemuck::Zeroable))]
#[repr(transparent)]
pub struct Flip(u32);

impl Flip {
    pub fn add(line: u32) -> Self {
        debug_assert!(line < REMOVE);
        Self(line)
    }

    pub fn remove(line: u32) -> Self {
        debug_assert!(line < REMOVE);
        Self(line | REMOVE)
    }

    pub fn line(self) -> u32 {
        self.0 & !REMOVE
    }

    /// Returns 1 if the line is added and -1 if it is removed.
    pub fn sign(self) -> f32 {
        if self.0 & REMOVE == 0 { 1.0 } else { -1.0 }
    }
}

/// Holds the residual `r = αCx − y`, starting at `x = 0`.
///
/// An evaluator does not track `x`. The caller must only add lines that are not drawn and remove lines that are.
pub trait Evaluator {
    /// Replaces the contents of `deltas` with the change in `‖r‖²` that each flip would cause on its own.
    fn evaluate(&mut self, flips: &[Flip], deltas: &mut Vec<f32>);

    /// Applies a flip to the residual.
    fn apply(&mut self, flip: Flip);

    /// Returns the residual.
    fn residual(&mut self) -> Vec<f32>;
}
