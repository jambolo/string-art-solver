//! Finds the set of lines whose superposition best reproduces an image.
//!
//! Minimizes `‖αCx − y‖²` over `x ∈ {0,1}^N`, where `y` is the target image, `C` is the coverage of each pixel by each
//! line, and `α` is the opacity of a line. `C` is never stored; its columns are rasterized on demand.
//!
//! - [`geometry`]: pin and line layouts
//! - [`raster`]: the columns of `C`
//! - [`problem`]: the problem definition
//! - [`evaluator`]: the residual and the cost of flipping lines, independent of the search strategy
//! - [`greedy`]: batched lazy greedy search, independent of the evaluator

pub mod evaluator;
pub mod geometry;
pub mod greedy;
pub mod problem;
pub mod raster;
