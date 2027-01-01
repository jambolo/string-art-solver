use super::{Evaluator, Flip};
use crate::problem::Problem;
use rayon::prelude::*;

/// Evaluates flips on all CPU cores.
pub struct CpuEvaluator<'a> {
    problem: &'a Problem,
    residual: Vec<f32>,
}

impl<'a> CpuEvaluator<'a> {
    pub fn new(problem: &'a Problem) -> Self {
        Self {
            problem,
            residual: problem.target().iter().map(|y| -y).collect(),
        }
    }
}

impl Evaluator for CpuEvaluator<'_> {
    fn evaluate(&mut self, flips: &[Flip], deltas: &mut Vec<f32>) {
        let alpha = self.problem.alpha();
        flips
            .par_iter()
            .with_min_len(64)
            .map(|flip| {
                let segment = self.problem.segments()[flip.line() as usize];
                let (dot, norm) = segment.pixels(self.problem.canvas()).fold(
                    (0.0, 0.0),
                    |(dot, norm), (pixel, coverage)| {
                        (
                            dot + coverage * self.residual[pixel],
                            norm + coverage * coverage,
                        )
                    },
                );
                alpha * (2.0 * flip.sign() * dot + alpha * norm)
            })
            .collect_into_vec(deltas);
    }

    fn apply(&mut self, flip: Flip) {
        let change = flip.sign() * self.problem.alpha();
        let segment = self.problem.segments()[flip.line() as usize];
        for (pixel, coverage) in segment.pixels(self.problem.canvas()) {
            self.residual[pixel] += change * coverage;
        }
    }

    fn residual(&mut self) -> Vec<f32> {
        self.residual.clone()
    }
}
