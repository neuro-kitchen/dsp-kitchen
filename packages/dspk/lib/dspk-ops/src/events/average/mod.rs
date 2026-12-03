//! Event-triggered averages on the device: the snippets of many events, grouped by the channel
//! they are centred on, reduced to a running mean and second central moment per group (Welford,
//! so batches merge exactly: [`crate::math::RunningMoments`] on the host), and the peak-to-peak
//! height of each snippet row. Spike templates (dspk-synapse), evoked potentials and averaged
//! heartbeats are such averages.

pub mod kernels;
pub mod peak_to_peak;
pub mod reduce;

pub use kernels::{grouped_welford_kernel, snippet_peak_to_peak_kernel};
pub use peak_to_peak::execute_snippet_peak_to_peak;
pub use reduce::{BatchTemplateStats, execute_reduce_templates_in_vram};
