//! Spike detection: locally exclusive peaks (SpikeInterface `locally_exclusive`) and matched
//! filtering with a prototype waveform (`matched_filtering`).

pub mod detect;
pub mod exclusive;
pub(crate) mod kernels;
pub mod matched;

pub use detect::{LocallyExclusiveDetector, Peak, PeakSign};
pub use exclusive::{Candidate, locally_exclusive};
pub use matched::{MatchedFilter, MatchedFilterOptions, MatchedPeak, convolution_weights, gather_points};
