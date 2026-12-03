//! The Kilosort family on the GPU: **Kilosort4** (Pachitariu, Sridhar, Pennington & Stringer,
//! Nature Methods 2024; feature `ks4`) and its fork **EMUsort** (O'Connell et al., eLife 2026;
//! feature `emusort`, [`emusort`]). Written from the papers and the published defaults, their
//! behaviour matched to upstream's code by reading it; no code copied. GPL-3.0, as both upstreams.
//!
//! Implemented stages: universal templates (`wPCA` / `wTEMP`) learned from the recording or loaded
//! from the predefined `wTEMP.npz` ([`templates`]), universal-template spike detection with `wPCA`
//! features on the device ([`detect`]), and the first graph-based clustering of those spikes into
//! units ([`clustering`]), learned templates ([`learned`]), learned-template matching
//! ([`matching`]), the clustering of the matched spikes with the refractory criterion, global
//! merges ([`merges`]), duplicate-spike removal and good / mua labels, driven over a whole
//! recording by [`runner`] (preprocessing fit: CAR, high-pass, local whitening), with Kilosort4's
//! drift correction ([`drift`]) and artifact blanking ([`artifacts`]). See the [documentation](https://neuro-kitchen.github.io/dsp-kitchen/plugins/synapse/reference/sorters/kilosort4/).

pub mod artifacts;
pub mod clustering;
pub mod contract;
pub mod delays;
pub mod detect;
pub mod drift;
#[cfg(feature = "emusort")]
pub mod emusort;
#[cfg(feature = "ks4")]
pub mod ks4;
pub mod learned;
pub mod matching;
pub mod runner;
pub mod templates;

pub use clustering::merges::{GlobalMergeOptions, MergedClusters, global_merges};
pub use clustering::{ClusteringOptions, SpikeClusters, cluster_spikes};
pub use detect::{CentreOptions, TemplateCentres, UniversalDetector, UniversalSpike, detect_universal};
pub use drift::{DriftCorrector, DriftModel, DriftOptions, DriftSpike, estimate_drift};
#[cfg(feature = "emusort")]
pub use emusort::{Emusort, EmusortConfig};
#[cfg(feature = "ks4")]
pub use ks4::{Kilosort4, kilosort4_provenance};
pub use learned::{LearnedTemplates, TemplateMergeOptions, learned_templates};
pub use matching::{MAX_PEELS, TemplateMatcher};
pub use runner::{
    ChannelDelays, FitSettings, FittedPreprocessing, Kilosort4Result, RunPlan, fit_kilosort4_preprocessing,
    fit_preprocessing, run_plan,
};
pub use templates::{
    ClipOptions, ClipScaling, LearnOptions, TemplateClustering, UniversalTemplates, extract_clips,
    learn_universal_templates, learn_universal_templates_with_progress,
};

use dspk_synapse::NeuralBand;

/// Shortest waveform `nt_ms` can give (samples).
const MIN_NT: usize = 3;

/// Detection thresholds (whitened σ) for the default 300–6000 Hz band. Upstream Kilosort4 uses 9
/// and 8 with a high-pass only; the band's upper edge lowers the whitened noise, so the same
/// thresholds detect ~36% more spikes. 10 and 9 give the same agreement with Kilosort4's saved
/// results as 9 and 8 with the high-pass (test recording, 2026-10-09; 11 and 10 miss spikes).
pub const TH_UNIVERSAL: f32 = 10.0;
pub const TH_LEARNED: f32 = 9.0;
/// Upstream Kilosort4's thresholds (high-pass only, `bandpass_high_hz = None`).
pub const UPSTREAM_TH_UNIVERSAL: f32 = 9.0;
pub const UPSTREAM_TH_LEARNED: f32 = 8.0;

/// Line-noise frequency of the notch (Hz): 60 (50 outside the Americas).
pub const LINE_NOISE_HZ: f64 = 60.0;

/// Default quality factor of the line-noise notch (−3 dB bandwidth `f / 30`: 2 Hz at 60 Hz).
pub const NOTCH_Q: f64 = 30.0;

/// `dspk-hub` catalog id of Kilosort4's predefined `wTEMP.npz` (`dspk_synapse::catalog`).
pub const KILOSORT4_WTEMP_ID: &str = "kilosort4/wtemp-v1";

/// Kilosort4 settings this crate uses, with upstream defaults (`kilosort/parameters.py`).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Kilosort4Config {
    /// Samples per waveform (odd). Used unless `nt_ms` is set.
    pub nt: usize,
    /// Waveform length in ms: when set, `nt` is `round(nt_ms · fs / 1000)` made odd for each
    /// recording (and `nt0min`, unless set, follows it), so one setting fits every sampling rate.
    pub nt_ms: Option<f64>,
    /// Sample a waveform's peak is aligned to; `None`: `int(20 · nt / 61)`.
    pub nt0min: Option<usize>,
    /// Universal-template detection threshold (whitened σ).
    pub th_universal: f32,
    /// Learned-template matching threshold (whitened σ).
    pub th_learned: f32,
    /// Single-channel thresholds for the clips the universal templates are learned from.
    pub th_single_ch: Vec<f32>,
    /// Learn `wPCA` / `wTEMP` from the recording (else load the predefined `wTEMP.npz`).
    pub templates_from_data: bool,
    /// Number of universal templates: the basic spike shapes used for the first detection.
    pub n_templates: usize,
    /// Number of temporal principal components that describe a waveform.
    pub n_pcs: usize,
    /// Every `nskip`-th batch is used for template learning.
    pub nskip: usize,
    #[serde(skip)]
    #[schemars(skip)]
    pub centres: CentreOptions,
    /// Common average reference before filtering.
    pub do_car: bool,
    /// Butterworth band-pass `bandpass_low_hz .. bandpass_high_hz` (order 3 per edge,
    /// forward-backward); off: no Butterworth (data already filtered).
    pub do_bandpass: bool,
    /// Lower edge of the band-pass (Hz).
    pub bandpass_low_hz: f64,
    /// Upper edge of the band-pass (Hz), below half the sample rate; `None`: no upper edge (a high-pass).
    pub bandpass_high_hz: Option<f64>,
    /// Line-noise notch after the band (off by default for Kilosort4).
    pub do_notch: bool,
    /// Line-noise frequency the notch removes (Hz): 60, or 50 outside the Americas.
    pub notch_hz: f64,
    /// Sharpness of the notch: its bandwidth is `notch_hz / notch_q`, so a higher value removes less around it.
    pub notch_q: f64,
    /// Channels in each local whitening neighbourhood.
    pub whitening_range: usize,
    /// Samples per batch.
    pub batch_size: usize,
    /// Clustering of the detected spikes into units ([`clustering`]).
    #[serde(skip)]
    #[schemars(skip)]
    pub clustering: ClusteringOptions,
    /// Alignment and merging of the units' templates into the learned templates ([`learned`]).
    #[serde(skip)]
    #[schemars(skip)]
    pub template_merge: TemplateMergeOptions,
    /// Most rounds of template matching per window; each round subtracts the spikes it found and looks again.
    pub max_peels: usize,
    /// Global merges of the final units ([`merges`]).
    pub global_merge: GlobalMergeOptions,
    /// Spikes of one unit within this many ms of its previous spike are duplicates and removed
    /// (`duplicate_spike_ms`; 0 keeps them). EMUsort's `duplicate_spike_bins = 7` is the same
    /// setting in samples (0.23 ms at 30 kHz).
    pub duplicate_spike_ms: f64,
    /// Same input on the same device gives the same spikes: the choices the autotuner makes that change the numbers are
    /// fixed for the run. Off, small differences between runs can move a spike across a threshold.
    pub reproducible: bool,
    /// How the universal templates are clustered: Kilosort4's k-means, or e-means to compare.
    pub template_clustering: TemplateClustering,
    /// Drift correction ([`drift`]): rigid by default, as upstream (`nblocks = 1`); `nblocks = 0`
    /// turns it off.
    pub drift: DriftOptions,
    /// Flip the data's sign first (`invert_sign`), for recordings whose spikes are positive.
    pub invert_sign: bool,
    /// Windows holding a whitened value at or above this (σ) are zeroed as artifacts; `None`: off, upstream's default.
    pub artifact_threshold: Option<f32>,
}

impl Default for Kilosort4Config {
    fn default() -> Self {
        Self {
            nt: 61,
            nt_ms: None,
            nt0min: None,
            th_universal: TH_UNIVERSAL,
            th_learned: TH_LEARNED,
            th_single_ch: vec![6.0],
            templates_from_data: true,
            n_templates: 6,
            n_pcs: 6,
            nskip: 25,
            centres: CentreOptions::default(),
            do_car: true,
            do_bandpass: true,
            bandpass_low_hz: NeuralBand::Ap.low_hz(),
            bandpass_high_hz: Some(NeuralBand::Ap.high_hz()),
            do_notch: false,
            notch_hz: LINE_NOISE_HZ,
            notch_q: NOTCH_Q,
            whitening_range: 32,
            batch_size: 60_000,
            clustering: ClusteringOptions::default(),
            template_merge: TemplateMergeOptions::default(),
            max_peels: MAX_PEELS,
            global_merge: GlobalMergeOptions::default(),
            duplicate_spike_ms: 0.25,
            reproducible: true,
            template_clustering: TemplateClustering::EMeans,
            drift: DriftOptions::default(),
            invert_sign: false,
            artifact_threshold: None,
        }
    }
}

impl Kilosort4Config {
    /// These settings for a recording at `sample_rate_hz`: with `nt_ms`, `nt` becomes
    /// `round(nt_ms · fs / 1000)`, made odd (at least 3), and `nt_ms` is cleared.
    pub fn resolved(&self, sample_rate_hz: f64) -> Self {
        let mut c = self.clone();
        if let Some(ms) = c.nt_ms.take() {
            let n = ((ms * sample_rate_hz / 1000.0).round() as usize).max(MIN_NT);
            c.nt = n | 1;
        }
        c
    }

    /// `nt0min`, defaulting to `int(20 · nt / 61)`.
    pub fn nt0min(&self) -> usize {
        self.nt0min.unwrap_or(20 * self.nt / 61)
    }

    pub fn clip_options(&self) -> ClipOptions {
        ClipOptions { nt: self.nt, nt0min: self.nt0min(), thresholds: self.th_single_ch.clone() }
    }

    pub fn learn_options(&self) -> LearnOptions {
        LearnOptions {
            n_pcs: self.n_pcs,
            n_templates: self.n_templates,
            clip_scaling: ClipScaling::PerClip,
            clustering: self.template_clustering,
            outlier_min_cluster_size: None,
            seed: 0,
        }
    }
}

#[cfg(test)]
mod config_tests {
    use super::*;

    #[test]
    fn nt_ms_gives_an_odd_window_per_sampling_rate() {
        let c = Kilosort4Config { nt_ms: Some(5.0), ..Default::default() };
        // 5 ms: 150 → 151 at 30 kHz, 122.07 → 122 → 123 at 24.4 kHz
        let at30 = c.resolved(30_000.0);
        assert_eq!((at30.nt, at30.nt_ms), (151, None));
        assert_eq!(at30.nt0min(), 20 * 151 / 61);
        assert_eq!(c.resolved(24_414.0625).nt, 123);
        // Without nt_ms, nt stands
        assert_eq!(Kilosort4Config::default().resolved(24_414.0625).nt, 61);
    }
}
