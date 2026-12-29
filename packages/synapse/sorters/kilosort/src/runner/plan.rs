//! What a run does ([`RunPlan`]) and the preprocessing it fits and may reuse
//! ([`FittedPreprocessing`]).

use dspk_ops::base::ChunkSchedule;
use dspk_ops::spatial::SpatialWhitening;
use dspk_ops::stages::StageChain;

use crate::Kilosort4Config;
use crate::templates::{LearnOptions, UniversalTemplates};

/// Sorter name of a Kilosort4 run in [`SortingOutput`](dspk_synapse::types::SortingOutput).
pub const KILOSORT4_SORTER: &str = "kilosort4";

/// Every `nskip`-th window, as upstream (`range(0, n_batches, nskip)`): a recording of `nskip`
/// windows or fewer is learned from window 0 alone (clip collection scans further only if that
/// gives too few clips to learn from).
pub(super) fn learning_stride(nskip: usize) -> usize {
    nskip.max(1)
}

/// What a run does: Kilosort4's settings plus the variant's additions.
#[derive(Debug, Clone)]
pub struct RunPlan {
    /// Sorter name in [`SortingOutput`](dspk_synapse::types::SortingOutput).
    pub sorter: &'static str,
    pub config: Kilosort4Config,
    pub learn: LearnOptions,
    /// Estimate and remove channel delays up to this many samples (EMUsort).
    pub max_channel_delay: Option<usize>,
    /// Predefined universal templates, used when `config.templates_from_data` is off (e.g.
    /// [`UniversalTemplates::from_npz`]); `None` pulls Kilosort4's `wTEMP.npz` from the hub.
    pub templates: Option<UniversalTemplates>,
    /// Preprocessing fitted by an earlier run on the same recording with the same fit settings
    /// (pass 1 is skipped), e.g. to compare template choices; checked with [`FitSettings`].
    pub fitted: Option<FittedPreprocessing>,
}

impl RunPlan {
    /// This plan for a recording at `sample_rate_hz` ([`Kilosort4Config::resolved`]).
    pub fn resolved(&self, sample_rate_hz: f64) -> Self {
        Self { config: self.config.resolved(sample_rate_hz), ..self.clone() }
    }

    pub fn kilosort4(config: &Kilosort4Config) -> Self {
        Self {
            sorter: KILOSORT4_SORTER,
            learn: config.learn_options(),
            config: config.clone(),
            max_channel_delay: None,
            templates: None,
            fitted: None,
        }
    }
}

/// Channel delays (EMUsort): per-channel delay (samples) and the reference channel.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChannelDelays {
    pub delays: Vec<isize>,
    pub reference: usize,
}

/// Everything pass 1 depends on: a [`FittedPreprocessing`] is reused only when these match.
#[derive(Debug, Clone, PartialEq)]
pub struct FitSettings {
    pub channels: usize,
    pub total_samples: u64,
    pub sample_rate_hz: f64,
    pub do_car: bool,
    pub do_bandpass: bool,
    pub bandpass_low_hz: f64,
    pub bandpass_high_hz: Option<f64>,
    pub do_notch: bool,
    pub notch_hz: f64,
    pub notch_q: f64,
    pub nt: usize,
    pub batch_size: usize,
    pub nskip: usize,
    pub whitening_range: usize,
    pub max_channel_delay: Option<usize>,
    pub reproducible: bool,
    pub invert_sign: bool,
}

impl FitSettings {
    pub fn of(plan: &RunPlan, info: &dspk_ops::base::RecordingInfo) -> Self {
        let ks = &plan.config;
        Self {
            channels: info.channel_count(),
            total_samples: info.samples,
            sample_rate_hz: info.sample_rate_hz(),
            do_car: ks.do_car,
            do_bandpass: ks.do_bandpass,
            bandpass_low_hz: ks.bandpass_low_hz,
            bandpass_high_hz: ks.bandpass_high_hz,
            do_notch: ks.do_notch,
            notch_hz: ks.notch_hz,
            notch_q: ks.notch_q,
            nt: ks.nt,
            batch_size: ks.batch_size,
            nskip: ks.nskip,
            whitening_range: ks.whitening_range,
            max_channel_delay: plan.max_channel_delay,
            reproducible: ks.reproducible,
            invert_sign: ks.invert_sign,
        }
    }
}

/// The fitted preprocessing of a run and the schedule it streams with.
#[derive(Debug, Clone)]
pub struct FittedPreprocessing {
    /// What it was fitted with.
    pub settings: FitSettings,
    /// Filtering (each optional: CAR, band-pass, notch) then local whitening.
    pub pipeline: StageChain,
    pub whitening: SpatialWhitening,
    pub channel_delays: Option<ChannelDelays>,
    pub schedule: ChunkSchedule,
    pub halos: (u64, u64),
}
