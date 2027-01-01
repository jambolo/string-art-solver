use string_art_solver::evaluator::{CpuEvaluator, Evaluator, Flip};
use string_art_solver::geometry::{ellipse_pins, segments};
use string_art_solver::greedy::{Options, solve};
use string_art_solver::problem::Problem;
use string_art_solver::raster::Canvas;

/// A bright off-center disc on a gradient.
fn problem(width: u32, height: u32, pins: usize, alpha: f32) -> Problem {
    let canvas = Canvas::new(width, height);
    let target = (0..height)
        .flat_map(|y| (0..width).map(move |x| (x as f32 / width as f32, y as f32 / height as f32)))
        .map(|(x, y)| {
            let disc = (x - 0.4).hypot(y - 0.6) < 0.2;
            if disc { 0.9 } else { 0.4 * x }
        })
        .collect();
    let lines = segments(canvas, &ellipse_pins(canvas, pins));
    Problem::new(canvas, target, lines, alpha)
}

/// Full greedy: evaluates every undrawn line before drawing each one.
fn naive(problem: &Problem) -> Vec<u32> {
    let mut evaluator = CpuEvaluator::new(problem);
    let mut undrawn: Vec<u32> = (0..problem.segments().len() as u32).collect();
    let (mut lines, mut deltas) = (Vec::new(), Vec::new());
    loop {
        let flips: Vec<_> = undrawn.iter().map(|&line| Flip::add(line)).collect();
        evaluator.evaluate(&flips, &mut deltas);
        let (index, &delta) = deltas
            .iter()
            .enumerate()
            .min_by(|a, b| a.1.total_cmp(b.1))
            .unwrap();
        if delta >= 0.0 {
            return lines;
        }
        let line = undrawn.remove(index);
        evaluator.apply(Flip::add(line));
        lines.push(line);
    }
}

/// Checks deltas and the residual against the definition of the cost.
fn check_evaluator(problem: &Problem, evaluator: &mut impl Evaluator) {
    let drawn = [3, 50, 200];
    for line in [3, 50, 77, 200] {
        evaluator.apply(Flip::add(line));
    }
    evaluator.apply(Flip::remove(77));
    let cost = |lines: &[u32]| problem.cost(&problem.render(lines));
    let before = cost(&drawn);

    let flips = [
        Flip::add(0),
        Flip::add(120),
        Flip::remove(50),
        Flip::remove(200),
    ];
    let after = [
        cost(&[3, 50, 200, 0]),
        cost(&[3, 50, 200, 120]),
        cost(&[3, 200]),
        cost(&[3, 50]),
    ];
    let mut deltas = vec![9.0; 10];
    evaluator.evaluate(&flips, &mut deltas);
    assert_eq!(deltas.len(), flips.len());
    for (delta, after) in deltas.iter().zip(after) {
        assert!((f64::from(*delta) - (after - before)).abs() < 1e-4);
    }

    let image = problem.render(&drawn);
    for ((r, b), y) in evaluator.residual().iter().zip(image).zip(problem.target()) {
        assert!((r - (b - y)).abs() < 1e-5);
    }
}

#[test]
fn cpu_evaluator_matches_the_cost() {
    let problem = problem(40, 30, 30, 0.2);
    check_evaluator(&problem, &mut CpuEvaluator::new(&problem));
}

#[test]
fn lazy_greedy_matches_full_greedy() {
    for (width, height, alpha) in [(24, 24, 0.1), (32, 20, 0.3), (16, 16, 1.0)] {
        let problem = problem(width, height, 40, alpha);
        let expected = naive(&problem);
        assert!(!expected.is_empty());
        for batch_size in [1, 7, 100, 10_000] {
            let options = Options {
                batch_size,
                ..Default::default()
            };
            let solution = solve(
                &mut CpuEvaluator::new(&problem),
                problem.segments().len(),
                options,
            );
            assert_eq!(
                solution.lines, expected,
                "alpha {alpha}, batch size {batch_size}"
            );
        }
    }
}

#[test]
fn max_lines_is_a_prefix_of_the_solution() {
    let problem = problem(24, 24, 40, 0.1);
    let run = |max_lines| {
        let options = Options {
            max_lines,
            ..Default::default()
        };
        solve(
            &mut CpuEvaluator::new(&problem),
            problem.segments().len(),
            options,
        )
        .lines
    };
    assert_eq!(run(5), run(usize::MAX)[..5]);
    assert!(run(0).is_empty());
}

#[test]
fn a_black_target_needs_no_lines() {
    let canvas = Canvas::new(16, 16);
    let lines = segments(canvas, &ellipse_pins(canvas, 20));
    let count = lines.len();
    let problem = Problem::new(canvas, vec![0.0; 256], lines, 0.5);
    let solution = solve(&mut CpuEvaluator::new(&problem), count, Options::default());
    assert!(solution.lines.is_empty());
}

#[cfg(feature = "gpu")]
mod gpu {
    use super::*;
    use string_art_solver::evaluator::{GpuError, GpuEvaluator};

    /// Returns `None` if the machine has no usable adapter.
    fn evaluator(problem: &Problem) -> Option<GpuEvaluator> {
        match GpuEvaluator::new(problem) {
            Ok(evaluator) => {
                println!("adapter: {}", evaluator.adapter().name);
                Some(evaluator)
            }
            Err(GpuError::NoAdapter) => {
                println!("skipped: no adapter");
                None
            }
            Err(e) => panic!("{e}"),
        }
    }

    #[test]
    fn gpu_evaluator_matches_the_cost() {
        let problem = problem(40, 30, 30, 0.2);
        if let Some(mut evaluator) = evaluator(&problem) {
            check_evaluator(&problem, &mut evaluator);
        }
    }

    #[test]
    fn gpu_deltas_match_cpu_deltas() {
        // Enough lines for more than one dispatch.
        let problem = problem(50, 64, 800, 0.1);
        let Some(mut gpu) = evaluator(&problem) else {
            return;
        };
        let mut cpu = CpuEvaluator::new(&problem);
        let flips: Vec<_> = (0..problem.segments().len() as u32)
            .map(Flip::add)
            .collect();
        let (mut a, mut b) = (Vec::new(), Vec::new());
        cpu.evaluate(&flips, &mut a);
        gpu.evaluate(&flips, &mut b);
        assert_eq!(a.len(), b.len());
        assert!(a.iter().zip(&b).all(|(a, b)| (a - b).abs() < 1e-4));
    }

    #[test]
    fn gpu_solution_is_as_good_as_cpu_solution() {
        let problem = problem(32, 32, 64, 0.1);
        let Some(mut gpu) = evaluator(&problem) else {
            return;
        };
        let count = problem.segments().len();
        let cost = |lines: &[u32]| problem.cost(&problem.render(lines));
        let a = cost(&solve(&mut CpuEvaluator::new(&problem), count, Options::default()).lines);
        let b = cost(&solve(&mut gpu, count, Options::default()).lines);
        assert!((a - b).abs() < 0.02 * a, "CPU {a}, GPU {b}");
    }
}
