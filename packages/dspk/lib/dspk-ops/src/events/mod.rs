//! Event trains of any signal (from dspk-synapse, plan 52): auto- and cross-correlograms,
//! instantaneous rate and bursts, event-triggered averages and peri-stimulus histograms.

pub mod average;
pub mod correlogram;
pub mod detect;
pub mod evoked;
pub mod rate;
pub mod snippets;

pub use correlogram::{Correlogram, compute_autocorrelogram, compute_crosscorrelogram};
pub use evoked::{
    AlignedRaster, DEFAULT_PSTH_BIN_MS, DEFAULT_PSTH_POST_MS, DEFAULT_PSTH_PRE_MS, MepMetrics, MepOptions, PsthOptions,
    PsthResult, StimulusTriggeredAverage, compute_aligned_raster, compute_psth, compute_stimulus_triggered_average,
    quantify_mep,
};
pub use rate::{BurstEpoch, FiringRateCurve, compute_instantaneous_firing_rate, detect_burst_epochs};
