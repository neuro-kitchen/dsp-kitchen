//! Spike detection: locally exclusive peaks (SpikeInterface `locally_exclusive`) and matched
//! filtering with a prototype waveform (`matched_filtering`).

pub mod detect;
pub(crate) mod kernels;
/// The locally exclusive rule: dspk-ops' ([`dspk_ops::peaks::exclusive`]).
pub use dspk_ops::peaks::exclusive;
pub mod matched;

pub use detect::{LocallyExclusiveDetector, Peak, PeakSign};
pub use exclusive::{Candidate, locally_exclusive};
pub use matched::{MatchedFilter, MatchedFilterOptions, MatchedPeak, convolution_weights, gather_points};
