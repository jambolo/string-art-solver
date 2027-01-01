# Design

The solver chooses which straight lines to draw between pins on a circle so that, together, they look as much like a given image as possible.

## Problem

| Symbol | Size  | Meaning                                                                  |
| ------ | ----- | ------------------------------------------------------------------------ |
| M      |       | Number of pixels, up to 2²⁰ (1024 × 1024)                                |
| N      |       | Number of candidate lines, about 8M                                      |
| y      | M     | Target intensity of each pixel, in [0, 1]                                |
| x      | N     | 1 if a line is drawn, otherwise 0                                        |
| C      | M × N | Coverage of each pixel by each line, in [0, 1]. Column j is c_j.         |
| α      |       | Opacity: the intensity a line adds to a pixel it fully covers, in (0, 1] |

The image produced by the lines is `αCx`. The solver minimizes the squared error:

```
f(x) = ‖αCx − y‖²,  x ∈ {0,1}^N
```

This is binary least squares, which is NP-hard. At this size a provably optimal answer is out of reach, so the goal is a good solution in about a minute.

Intensity means the amount of line, not brightness. For light lines on a dark background, they are the same. For dark thread on a light background, y is the inverted image.

## Model

**Candidate lines.** Pins are evenly spaced around the circle, and every pair of pins is a candidate. P pins give P(P − 1)/2 lines, so P = 4 × the image width gives N ≈ 8M.

**Coverage.** A line covers two adjacent pixels at each step along its longer axis, with weights that sum to 1 (Xiaolin Wu's method). Positions are fixed point, so the CPU and GPU agree on every pixel and weight.

**Opacity.** α sets the trade-off between tone and effort. A smaller α gives finer gray levels, but needs proportionally more lines, and therefore more time.

**Overlap.** Intensities add without limit. Real thread saturates, but a linear model keeps the cost of a change cheap to compute. The squared error already discourages going over the target.

## Cost of a change

The solver keeps the residual `r = αCx − y`. Adding a line (s = 1) or removing one (s = −1) changes the cost by:

```
Δ_j = 2sα(c_j · r) + α²‖c_j‖²
```

and then `r` becomes `r + sα·c_j`. Both involve only the pixels on that line, about √M of them.

C would have about 10¹⁰ nonzero values at full size, or roughly 80 GB, so it is never stored. Each line is rasterized whenever it is needed. What remains (the residual, the lines, and their costs) takes a few hundred megabytes at most.

## Search

The search is greedy: start with nothing drawn, repeatedly draw the line with the lowest Δ, and stop when no line has a negative Δ.

Done directly, this evaluates every line for every line drawn. Two properties avoid that.

**Costs only rise.** Coverage is never negative, so drawing line k changes the Δ of every other undrawn line j by `2α²(c_j · c_k) ≥ 0`. Therefore:

- An outdated Δ is a lower bound on the current one.
- A line whose Δ is not negative will never be worth drawing, and can be discarded.

**Evaluation is parallel.** Lines are evaluated independently, so evaluating thousands at once is efficient, especially on a GPU.

The algorithm is:

1. Evaluate every line. Discard those with Δ ≥ 0 and put the rest in a priority queue.
2. Move the lines with the lowest bounds from the queue to a batch. If there are none, stop.
3. Evaluate the batch, and discard lines with Δ ≥ 0.
4. If the best line in the batch is no worse than the lowest bound in the queue, draw it and go to step 3.
5. Otherwise, a line outside the batch might be better. Return the batch to the queue with its updated costs and go to step 2.

The result is the same as evaluating every line every time, apart from the effects of floating-point rounding. The batch size affects only speed: a larger batch is replaced less often, but costs more to evaluate.

## Separation of concerns

The search needs only three operations: evaluate a set of changes, apply a change, and read the residual. Everything about pixels and hardware is behind them. As a result:

- The CPU and GPU versions are interchangeable. The CPU version is the reference for testing the GPU version.
- Another search can reuse evaluation unchanged. Removing lines is supported for this reason, although the greedy search never does it.

On the GPU, the residual and lines stay in GPU memory. The priority queue and the choice of line stay on the CPU, so each batch costs one round trip. Large evaluations are split up so that none runs long enough to trigger the operating system's GPU timeout.

## Alternatives rejected

- **Relaxing x to [0, 1] and rounding.** Only a tiny fraction of the lines is drawn. The relaxed solution can spread small weights over many lines, and most would round to 0.
- **Precomputing how lines interact (CᵀC).** Most lines cross, so this N × N matrix is far from sparse and much too large.

## Performance

Measured with `images/einstein-1024.png`, `--dark`, α = 0.1, and a batch size of 16,384, on an RTX 3080 Laptop GPU under WSL (OpenGL through Direct3D 12):

| Image | N    | Lines drawn | Batches | Time    |
| ----- | ---- | ----------- | ------- | ------- |
| 256²  | 0.5M | 2,231       | 2,639   | 5 s     |
| 512²  | 2.1M | 4,402       | 6,150   | 8 s     |
| 1024² | 8.4M | 8,727       | 15,966  | 21-22 s |

Lazy evaluation needs only one or two batches per line drawn. A batch size of 65,536 needed fewer batches but took 24 s in the largest case.

## Limitations

- **Greedy is not optimal.** Lines are never reconsidered, so an early choice can turn out to be poor. Removing or swapping lines afterward could lower the cost.
- **Diagonal lines are too faint.** Coverage is constant per step, not per unit length, so a 45° line has about 30% less intensity per unit length than a horizontal one.
- **Corners are unreachable.** Pixels outside the circle of pins are never covered, but still count toward the error.
- **Error is per pixel.** The cost ignores that the eye blends nearby lines, so the reported error can look worse than the image does.
- **Results vary slightly by device.** Rounding differs between GPUs and drivers, which can change which of two nearly equal lines is drawn.
- **Grayscale only.** There is one thread color, and color images are reduced to brightness.
