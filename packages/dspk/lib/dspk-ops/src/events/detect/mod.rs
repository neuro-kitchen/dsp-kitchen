//! Events from a signal: per-channel candidates from peak finding ([`crate::peaks`]), accepted by
//! each detector's score (threshold on the noise level, nonlinear energy, an adaptive threshold, a
//! matched filter) and spaced by [`SpikeSpacing`]. Two detectors of the same events, kept side by
//! side, each saying in its notes how it differs from the other: [`threshold`] (the classical,
//! two stages: per channel, then dspk-synapse's spatial dedup) and [`locally_exclusive`]
//! (SpikeInterface's, one pass among neighbouring channels). Nothing here needs a probe: channels
//! are given by their positions.

pub mod adaptive;
mod device;
mod event;
pub mod locally_exclusive;
pub mod matched_filter;
pub mod neo;
pub mod noise;
mod spacing;
pub mod threshold;

pub use crate::peaks::DistanceRule;
pub use adaptive::AdaptiveThresholdDetector;
pub use device::execute_detect_spikes_in_vram;
pub use event::{SpikeDetector, SpikeEvent};
pub use locally_exclusive::LocallyExclusiveDetector;
pub use matched_filter::{MatchedFilterSpikeDetector, canonical_biphasic_prototype, detect_spikes_matched_filter};
pub use neo::{NeoSpikeDetector, compute_neo_energy, detect_spikes_neo};
pub use noise::{estimate_noise_rms, estimate_noise_std, estimate_noise_trimmed, interquartile_range, standard_error};
pub use spacing::SpikeSpacing;
pub use threshold::{
    SpikePolarity, ThresholdSpikeDetector, detect_spikes_threshold, detect_spikes_threshold_with_sigma,
    detection_heights,
};
