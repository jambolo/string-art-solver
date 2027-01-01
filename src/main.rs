use clap::{Parser, ValueEnum};
use image::imageops::FilterType;
use image::{GrayImage, ImageReader};
use std::error::Error;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::time::Instant;
use string_art_solver::evaluator::CpuEvaluator;
#[cfg(feature = "gpu")]
use string_art_solver::evaluator::GpuEvaluator;
use string_art_solver::geometry::{ellipse_pins, pairs, segments};
use string_art_solver::greedy::{Options, solve};
use string_art_solver::problem::Problem;
use string_art_solver::raster::Canvas;

#[derive(Clone, Copy, ValueEnum)]
enum Backend {
    Cpu,
    #[cfg(feature = "gpu")]
    Gpu,
}

/// Reproduces an image with straight lines between pins on a circle.
#[derive(Parser)]
#[command(version)]
struct Args {
    /// Input image. It is cropped to a square.
    input: PathBuf,
    /// Output image
    output: PathBuf,
    /// Write the lines to this file as CSV pin pairs, in drawing order
    #[arg(long)]
    lines: Option<PathBuf>,
    /// Width and height of the output
    #[arg(long, default_value_t = 256, value_parser = clap::value_parser!(u32).range(16..=1024))]
    size: u32,
    /// Number of pins [default: 4 x size]
    #[arg(long, value_parser = clap::value_parser!(u32).range(2..=4096))]
    pins: Option<u32>,
    /// Opacity of a line, in (0, 1]
    #[arg(long, default_value_t = 0.1, value_parser = parse_alpha)]
    alpha: f32,
    /// Draw dark lines on a light background
    #[arg(long)]
    dark: bool,
    /// Maximum number of lines
    #[arg(long)]
    max_lines: Option<usize>,
    /// Number of lines to evaluate at a time
    #[arg(long, default_value_t = Options::default().batch_size as u32, value_parser = clap::value_parser!(u32).range(1..))]
    batch_size: u32,
    /// Where to evaluate lines
    #[cfg_attr(feature = "gpu", arg(long, value_enum, default_value = "gpu"))]
    #[cfg_attr(not(feature = "gpu"), arg(long, value_enum, default_value = "cpu"))]
    backend: Backend,
}

fn parse_alpha(s: &str) -> Result<f32, String> {
    let alpha: f32 = s.parse().map_err(|e| format!("{e}"))?;
    if alpha > 0.0 && alpha <= 1.0 {
        Ok(alpha)
    } else {
        Err("must be in (0, 1]".into())
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let args = Args::parse();
    // Converts between image brightness and line intensity.
    let polarity = |v: f32| if args.dark { 1.0 - v } else { v };

    let input = ImageReader::open(&args.input)?
        .with_guessed_format()?
        .decode()?;
    let target = input
        .resize_to_fill(args.size, args.size, FilterType::Lanczos3)
        .into_luma8()
        .iter()
        .map(|&v| polarity(f32::from(v) / 255.0))
        .collect();
    let canvas = Canvas::new(args.size, args.size);
    let pin_count = args.pins.unwrap_or(4 * args.size) as usize;
    let candidates = segments(canvas, &ellipse_pins(canvas, pin_count));
    let problem = Problem::new(canvas, target, candidates, args.alpha);

    let count = problem.segments().len();
    let options = Options {
        batch_size: args.batch_size as usize,
        max_lines: args.max_lines.unwrap_or(usize::MAX),
    };
    let start = Instant::now();
    let solution = match args.backend {
        Backend::Cpu => solve(&mut CpuEvaluator::new(&problem), count, options),
        #[cfg(feature = "gpu")]
        Backend::Gpu => {
            let mut evaluator = GpuEvaluator::new(&problem)?;
            let adapter = evaluator.adapter();
            eprintln!("Adapter: {} ({:?})", adapter.name, adapter.backend);
            solve(&mut evaluator, count, options)
        }
    };
    let elapsed = start.elapsed();

    let image = problem.render(&solution.lines);
    let rms = (problem.cost(&image) / canvas.pixel_count() as f64).sqrt();
    println!(
        "{} of {count} lines, RMS error {rms:.4}, {} batches, {:.1} s",
        solution.lines.len(),
        solution.batches,
        elapsed.as_secs_f64()
    );

    let pixels = image
        .iter()
        .map(|&v| (polarity(v.min(1.0)) * 255.0).round() as u8)
        .collect();
    GrayImage::from_raw(args.size, args.size, pixels)
        .ok_or("the output image has the wrong size")?
        .save(&args.output)?;

    if let Some(path) = args.lines {
        let pins: Vec<_> = pairs(pin_count).collect();
        let mut file = BufWriter::new(File::create(path)?);
        for &line in &solution.lines {
            let (a, b) = pins[line as usize];
            writeln!(file, "{a},{b}")?;
        }
        file.flush()?;
    }
    Ok(())
}
