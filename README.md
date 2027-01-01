# string-art-solver

[![CI](https://github.com/jambolo/string-art-solver/actions/workflows/ci.yml/badge.svg)](https://github.com/jambolo/string-art-solver/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/jambolo/string-art-solver/branch/develop/graph/badge.svg)](https://codecov.io/gh/jambolo/string-art-solver/tree/develop)

Reproduces an image with straight lines between pins on a circle, by batched lazy greedy search.

## Building

Install the current stable [Rust](https://rustup.rs) toolchain, then run:

```sh
cargo build --release
```

The program is `target/release/string-art-solver`. To build without GPU support, add `--no-default-features`.

## Usage

```
string-art-solver [OPTIONS] <INPUT> <OUTPUT>
```

For example:

```sh
target/release/string-art-solver input.png output.png --size 512 --alpha 0.1 --lines lines.csv
```

| Argument   | Description                                                                                        |
| ---------- | -------------------------------------------------------------------------------------------------- |
| `<INPUT>`  | Input image, PNG or JPEG. It is cropped to a centered square, resized, and converted to grayscale. |
| `<OUTPUT>` | Output image, always grayscale. The extension sets the format: `.png`, `.jpg`, or `.jpeg`.         |

| Option             | Default    | Description                                                                 |
| ------------------ | ---------- | --------------------------------------------------------------------------- |
| `--size <N>`       | 256        | Width and height of the output in pixels, 16 to 1024                        |
| `--pins <N>`       | 4 × size   | Number of pins on the circle, 2 to 4096                                     |
| `--alpha <A>`      | 0.1        | Opacity of a line, greater than 0 and at most 1. Lower values give finer gray levels but need more lines and time. |
| `--dark`           | off        | Draw dark lines on a light background instead of light lines on a dark one  |
| `--max-lines <N>`  | no limit   | Stop after drawing this many lines                                          |
| `--lines <FILE>`   | none       | Write the lines to a CSV file, in drawing order                             |
| `--backend <B>`    | `gpu`      | Where to evaluate lines: `gpu` or `cpu`. Without the `gpu` feature, only `cpu` is available and is the default. |
| `--batch-size <N>` | 16384      | Number of lines to evaluate at a time, at least 1. Affects only the speed. |
| `-h`, `--help`     |            | Print help                                                                  |
| `-V`, `--version`  |            | Print the version                                                           |

Each row of the CSV file is a pair of pin numbers, with no header. Pin 0 is at the right edge of the circle, and the
numbers increase clockwise.

### Quality and speed

| Option         | Quality                                                                            | Speed                                                                        |
| -------------- | ---------------------------------------------------------------------------------- | ---------------------------------------------------------------------------- |
| `--alpha`      | Largest effect. Lower values give finer grays and more detail.                     | Time grows roughly as 1/alpha.                                               |
| `--size`       | Higher values give finer lines and more detail, up to the resolution of the input. | Large effect: lines are longer, more are needed, and the default pin count rises. |
| `--pins`       | More pins give a wider choice of lines, with diminishing returns.                  | The number of candidate lines, and so memory and setup time, grows as pins². |
| `--max-lines`  | Lower only if it stops the search early.                                           | Lower values are faster.                                                     |
| `--dark`       | Depends on the image.                                                              | Faster if the image is mostly light.                                         |
| `--batch-size` | None                                                                               | Depends on the size and the hardware.                                        |
| `--backend`    | None, apart from rounding differences                                              | `gpu` is usually faster for large problems, given a hardware GPU.            |

For better quality, lower `--alpha` first, then raise `--size`.

## Development

See [DEVELOPMENT.md](DEVELOPMENT.md) for the code structure, testing, and using an NVIDIA GPU under WSL, and
[DESIGN.md](DESIGN.md) for how the solver works.
