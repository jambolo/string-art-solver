//! Batched lazy greedy search.
//!
//! Repeatedly draws the line that reduces the cost the most. Drawing a line can only raise the deltas of the others, so
//! an outdated delta is a lower bound. Only a batch of the lines with the lowest bounds is kept up to date. Its best line
//! is the best overall if no bound outside the batch is lower.

use crate::evaluator::{Evaluator, Flip};
use std::cmp::Ordering;

#[derive(Clone, Copy, Debug)]
pub struct Options {
    /// The number of lines to evaluate at a time. Affects only the speed.
    pub batch_size: usize,
    /// The maximum number of lines to draw.
    pub max_lines: usize,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            batch_size: 1 << 14,
            max_lines: usize::MAX,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Solution {
    /// The indexes of the drawn lines in the order that they were drawn.
    pub lines: Vec<u32>,
    /// The number of batches evaluated.
    pub batches: usize,
}

/// A line that is not drawn and a lower bound of its delta. Ordered by delta, then by line.
#[derive(Clone, Copy, Debug)]
struct Candidate {
    delta: f32,
    line: u32,
}

impl Ord for Candidate {
    fn cmp(&self, other: &Self) -> Ordering {
        self.delta
            .total_cmp(&other.delta)
            .then(self.line.cmp(&other.line))
    }
}

impl PartialOrd for Candidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for Candidate {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}

impl Eq for Candidate {}

/// A priority queue of candidates with negative deltas, grouped into buckets by delta.
///
/// Moving a large batch in or out takes time proportional to its size, unlike with a heap.
struct BucketQueue {
    /// Higher buckets hold lower deltas.
    buckets: Vec<Vec<Candidate>>,
    /// No bucket above this one has candidates.
    top: usize,
}

impl BucketQueue {
    /// Low bits of a delta that do not affect its bucket. Leaves 512 buckets per power of 2.
    const SHIFT: u32 = 14;

    fn new() -> Self {
        Self {
            buckets: vec![Vec::new(); 1 << (31 - Self::SHIFT)],
            top: 0,
        }
    }

    fn push(&mut self, candidate: Candidate) {
        debug_assert!(candidate.delta < 0.0);
        // The bits of positive floats have the same order as their values.
        let bucket = ((-candidate.delta).to_bits() >> Self::SHIFT) as usize;
        self.buckets[bucket].push(candidate);
        self.top = self.top.max(bucket);
    }

    /// Moves the `count` lowest candidates, or all if there are fewer, to `out` in any order.
    fn pop_lowest(&mut self, mut count: usize, out: &mut Vec<Candidate>) {
        while count > 0 {
            let bucket = &mut self.buckets[self.top];
            if bucket.len() > count {
                bucket.select_nth_unstable(count);
                out.extend(bucket.drain(..count));
                return;
            }
            count -= bucket.len();
            out.append(bucket);
            if self.top == 0 {
                return;
            }
            self.top -= 1;
        }
    }

    /// Returns the lowest candidate.
    fn lowest(&mut self) -> Option<Candidate> {
        while self.top > 0 && self.buckets[self.top].is_empty() {
            self.top -= 1;
        }
        self.buckets[self.top].iter().min().copied()
    }
}

/// Draws lines from `0..line_count` until no line reduces the cost. No lines may be drawn in `evaluator` yet.
///
/// # Panics
/// Panics if the batch size is 0.
pub fn solve(evaluator: &mut impl Evaluator, line_count: usize, options: Options) -> Solution {
    assert!(options.batch_size > 0, "the batch size must not be 0");
    let mut solution = Solution::default();
    let mut deltas = Vec::new();

    let mut flips: Vec<_> = (0..line_count as u32).map(Flip::add).collect();
    evaluator.evaluate(&flips, &mut deltas);
    // Deltas never decrease, so a line that does not reduce the cost now never will.
    let mut rest = BucketQueue::new();
    (0..)
        .zip(&deltas)
        .filter(|&(_, &delta)| delta < 0.0)
        .for_each(|(line, &delta)| rest.push(Candidate { delta, line }));

    let mut batch: Vec<Candidate> = Vec::new();
    while solution.lines.len() < options.max_lines {
        // Replace the batch with the lowest bounds.
        batch.drain(..).for_each(|c| rest.push(c));
        rest.pop_lowest(options.batch_size, &mut batch);
        if batch.is_empty() {
            break;
        }
        let outside = rest.lowest();

        // Draw from the batch for as long as it contains the best line.
        while solution.lines.len() < options.max_lines {
            flips.clear();
            flips.extend(batch.iter().map(|c| Flip::add(c.line)));
            evaluator.evaluate(&flips, &mut deltas);
            solution.batches += 1;
            for (candidate, &delta) in batch.iter_mut().zip(&deltas) {
                candidate.delta = delta;
            }
            batch.retain(|c| c.delta < 0.0);

            let Some((index, &best)) = batch.iter().enumerate().min_by_key(|(_, c)| **c) else {
                break;
            };
            if outside.is_some_and(|outside| outside < best) {
                break;
            }
            evaluator.apply(Flip::add(best.line));
            solution.lines.push(best.line);
            batch.swap_remove(index);
        }
    }
    solution
}
