//! Spike detection: the per-channel detectors are dspk-ops' ([`dspk_ops::events::detect`],
//! re-exported here); what needs a probe stays: spatial deduplication, one spike seen on
//! neighbouring contacts.

pub mod dedup;
pub(crate) mod kernels;
pub mod recording;

pub use dedup::{
    DedupNeighbours, DeduplicatedSpike, StreamingDedup, deduplicate_spikes_spatial, deduplicate_spikes_spatial_device,
};
pub use dspk_ops::events::detect::{
    AdaptiveThresholdDetector, DistanceRule, MatchedFilterSpikeDetector, NeoSpikeDetector, SpikeEvent, SpikePolarity,
    SpikeSpacing, ThresholdSpikeDetector, adaptive, canonical_biphasic_prototype, compute_neo_energy,
    detect_spikes_matched_filter, detect_spikes_neo, detect_spikes_threshold, detect_spikes_threshold_with_sigma,
    detection_heights, estimate_noise_rms, estimate_noise_std, estimate_noise_trimmed, execute_detect_spikes_in_vram,
    interquartile_range, matched_filter, neo, noise, standard_error, threshold,
};
