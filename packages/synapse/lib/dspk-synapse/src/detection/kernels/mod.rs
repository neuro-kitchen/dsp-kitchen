//! Kernels of spike detection: the spatial de-duplication of peaks across neighbouring channels.

mod dedup;

pub use dedup::*;
