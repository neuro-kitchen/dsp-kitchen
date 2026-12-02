//! Events from a signal: per-channel candidates from peak finding ([`crate::peaks`]), accepted by
//! each detector's score (threshold on the noise level, nonlinear energy, an adaptive threshold, a
//! matched filter) and spaced by [`SpikeSpacing`]. Two detectors of the same events, kept side by
//! side, each saying in its notes how it differs from the other: [`threshold`] (the classical,
//! two stages: per channel, then dspk-synapse's spatial dedup) and [`locally_exclusive`]
//! (SpikeInterface's, one pass among neighbouring channels). Nothing here needs a probe: channels
//! are given by their positions.

pub mod adaptive;
mod adaptive_device;
mod device;
mod event;
mod flat_peaks;
mod kernels;
pub mod locally_exclusive;
pub mod matched_filter;
pub mod neo;
mod neo_device;
pub mod noise;
mod place;
mod spacing;
pub mod threshold;

pub use crate::peaks::DistanceRule;
pub use adaptive::AdaptiveThresholdDetector;
pub use adaptive_device::execute_detect_spikes_adaptive;
pub use device::execute_detect_spikes_in_vram;
pub use event::{SpikeDetector, SpikeEvent};
pub use locally_exclusive::LocallyExclusiveDetector;
pub use matched_filter::{MatchedFilterSpikeDetector, canonical_biphasic_prototype, detect_spikes_matched_filter};
pub use neo::{NeoSpikeDetector, compute_neo_energy, detect_spikes_neo};
pub use neo_device::execute_detect_spikes_neo;
pub use noise::{estimate_noise_rms, estimate_noise_std, estimate_noise_trimmed, interquartile_range, standard_error};
pub use place::{DetectPlace, detect_spikes_adaptive_with, detect_spikes_neo_with};
pub use spacing::SpikeSpacing;
pub use threshold::{
    SpikePolarity, ThresholdSpikeDetector, detect_spikes_threshold, detect_spikes_threshold_with_sigma,
    detection_heights,
};

/// Noise without equal neighbours and large negative spikes, for the detectors' tests.
#[cfg(test)]
fn test_trace(channels: usize, samples: usize) -> Vec<f32> {
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut x: Vec<f32> = (0..channels * samples)
        .map(|_| {
            state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            ((state >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 10.0
        })
        .collect();
    for ch in 0..channels {
        for t in (200 + 37 * ch..samples - 5).step_by(700) {
            for (k, v) in [20.0f32, -95.0, 35.0].into_iter().enumerate() {
                x[ch * samples + t + k] += v;
            }
        }
    }
    x
}
