# AGENTS.md

This file provides guidance to AI coding agents working with code in this repository.

## Documentation

Read these instead of expecting the information here, and keep them current when the code changes:

- [README.md](README.md): building, command-line options, and their effect on quality and speed
- [DEVELOPMENT.md](DEVELOPMENT.md): module structure, checks to run, CPU/GPU code that must match, releases, and GPU use under WSL
- [DESIGN.md](DESIGN.md): the algorithm, the reasons behind it, rejected alternatives, and measured performance

## Running one test

```sh
cargo test --test solver lazy_greedy_matches_full_greedy
cargo test --lib raster::tests::coverage_is_split_between_neighbors
```

## Across modules

- A line is identified everywhere by its index in the order of `geometry::pairs`. `segments`, `Flip`, `Solution::lines`, and the CSV output all depend on that order.
- `lazy_greedy_matches_full_greedy` requires the same lines in the same order as an exhaustive search at every batch size. Changes to the search for speed must preserve that.

## Measuring performance

- Use a release build, and check the `Adapter:` line that the program prints. `llvmpipe` means the GPU backend is running in software on the CPU.
- Evaluation is only part of the time. The queue in `greedy` runs on one CPU thread, so time them separately before optimizing either.
