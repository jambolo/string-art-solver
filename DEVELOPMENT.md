# Development

See [README.md](README.md) for building and usage, and [DESIGN.md](DESIGN.md) for the algorithm and the reasons behind it.

## Structure

| Module      | Contents                                                        |
| ----------- | --------------------------------------------------------------- |
| `geometry`  | Pin and line layouts                                            |
| `raster`    | Anti-aliased coverage of each pixel by a line                   |
| `problem`   | Target, candidate lines, and opacity; rendering and cost        |
| `evaluator` | `Evaluator` trait (cost of adding or removing lines), CPU, GPU  |
| `greedy`    | Batched lazy greedy search over any `Evaluator`                 |

The modules form a library, and `src/main.rs` is the command-line program that uses it. The GPU evaluator's shader is
`src/evaluator/gpu.wgsl`. Integration tests are in `tests/solver.rs`.

The `gpu` feature (wgpu) is on by default.

## Checks

```sh
cargo test
cargo test --no-default-features
cargo fmt --all --check
cargo clippy --all-targets --all-features -- -D warnings
```

CI does not test without the `gpu` feature, so run that locally.

GPU tests pass without testing anything if there is no usable adapter. To see which adapter they used, or whether they
were skipped:

```sh
cargo test gpu -- --nocapture
```

## Keeping the CPU and GPU in sync

The CPU evaluator is the reference for the GPU evaluator. These are duplicated in `gpu.wgsl` and must match:

- The layout of `Segment` and the rasterization, in `src/raster.rs`
- The layout of `Flip`, in `src/evaluator/mod.rs`

## CI and releases

- **CI** builds and tests on Linux and Windows for pushes to `master`, `develop`, and `release/**`, and for pull
  requests. Pull requests are also checked with rustfmt and Clippy. Coverage is uploaded to Codecov from `develop`.
- **Release** runs on pushes to `master`. If the version in `Cargo.toml` has no tag, it tags the commit `v<version>` and
  merges it into `develop`. Update the version before merging into `master`.

## WSL

To use an NVIDIA GPU under WSL, select it through Mesa's Direct3D 12 driver:

```sh
export GALLIUM_DRIVER=d3d12 MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA
```

With these set, Mesa crashes when a thread other than the main thread has used the GPU and exits, which includes
`cargo test`. Unset them to run the tests.
