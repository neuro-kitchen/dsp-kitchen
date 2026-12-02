//! The kernels of event-triggered averages: the grouped Welford moments and the snippets'
//! peak-to-peak heights.

mod peak_to_peak;
mod welford;

pub use peak_to_peak::snippet_peak_to_peak_kernel;
pub use welford::grouped_welford_kernel;
