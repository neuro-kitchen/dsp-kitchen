//! MountainSort 5 (Chung et al., Neuron 2017; `flatironinstitute/mountainsort5`, Apache-2.0),
//! ported from its source: locally exclusive detection ([`detect`]), masked snippets
//! ([`snippets`]), PCA and the isosplit6 subdivision method ([`scheme1::subdivision`],
//! [`isosplit6`]: this crate's port of `magland/isosplit6`), median templates and alignment ([`templates`],
//! [`scheme1`]), then per-channel classifiers over the whole recording ([`scheme2`]), driven by
//! [`runner`]. Stages, settings and our choices: the book's MountainSort 5 pages.

pub mod contract;
pub mod detect;
pub mod isosplit6;
pub mod runner;
pub mod scheme1;
pub mod scheme2;
pub mod snippets;
pub mod templates;

pub use detect::{DetectOptions, Detections, Detector};
pub use runner::{MOUNTAINSORT5_SORTER, Mountainsort5Result, run};
pub use scheme1::subdivision::{SubdivisionOptions, isosplit6_subdivision, isosplit6_subdivision_with_progress};
pub use scheme1::{ClusteringParams, Events, Scheme1Output, cluster_events, cluster_events_with_progress};
pub use scheme2::{ClassifierParams, Classifiers};
pub use snippets::{MaskedSnippets, SnippetRows};

use crate::isosplit6::IsosplitOptions;
use dspk_ops::linalg::TopComponentsOptions;

use dspk_synapse::provenance::{Attributed, Paper, Provenance, ProvenanceKind, UpstreamCode};

/// One pass (scheme 1) or train on a stretch and classify everything (scheme 2, the default).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum Scheme {
    One,
    #[default]
    Two,
}

/// Where scheme 2's training stretch comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum TrainingSampling {
    /// The first `training_duration_sec`.
    Initial,
    /// 10 s chunks spread evenly over the recording.
    #[default]
    Uniform,
}

/// MountainSort 5 settings: the package's defaults, and SpikeInterface's wrapper's where the
/// package leaves them to the caller (book: MountainSort 5 parameters).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Mountainsort5Config {
    /// Sorting scheme: `one` clusters the whole recording; `two` trains on part of it, then classifies every spike.
    pub scheme: Scheme,
    /// Common average reference first (not in the wrapper: off).
    pub do_car: bool,
    /// Band-pass (a high-pass without an upper edge): SpikeInterface's `bandpass_filter`,
    /// Butterworth order 5, forward-backward.
    pub do_bandpass: bool,
    /// Lower edge of the band-pass (Hz).
    pub bandpass_low_hz: f64,
    /// Upper edge of the band-pass (Hz), below half the sample rate; `None`: no upper edge (a high-pass).
    pub bandpass_high_hz: Option<f64>,
    /// Line-noise notch after the band-pass.
    pub do_notch: bool,
    /// Line-noise frequency the notch removes (Hz): 60, or 50 outside the Americas.
    pub notch_hz: f64,
    /// Sharpness of the notch: its bandwidth is `notch_hz / notch_q`, so a higher value removes less around it.
    pub notch_q: f64,
    /// Global ZCA whitening (SpikeInterface's `whiten`).
    pub do_whiten: bool,
    /// The whitening is fitted on this many chunks of `whitening_chunk_ms`, evenly spaced.
    pub whitening_chunks: usize,
    /// Length of each of those pieces (ms).
    pub whitening_chunk_ms: f64,
    /// SpikeInterface's `eps` for data in µV (median square ≥ 1); values below
    /// `dspk_ops::spatial::MIN_WHITENING_EPSILON` act as that floor.
    pub whitening_epsilon: f32,
    /// Detection threshold (whitened units). Scheme 2: of the classification phase.
    pub detect_threshold: f32,
    /// −1 negative peaks, +1 positive, 0 both.
    pub detect_sign: i8,
    /// Peaks closer than this (ms) on neighbouring channels count as one; the largest is kept.
    pub detect_time_radius_ms: f64,
    /// Scheme 1's detection neighbourhood (µm; `None`: all channels).
    pub scheme1_detect_channel_radius_um: Option<f32>,
    /// Detection neighbourhood of scheme 2's training phase (µm; `None`: all channels).
    pub phase1_detect_channel_radius_um: Option<f32>,
    /// Detection threshold of scheme 2's training phase (whitened units).
    pub phase1_detect_threshold: f32,
    /// As `detect_time_radius_ms`, for scheme 2's training phase (ms).
    pub phase1_detect_time_radius_ms: f64,
    /// Detection neighbourhood of scheme 2's classification phase (µm; `None`: all channels).
    pub detect_channel_radius_um: Option<f32>,
    /// Samples kept before each spike's peak.
    pub snippet_t1: usize,
    /// Samples kept after each spike's peak.
    pub snippet_t2: usize,
    /// A spike's waveform uses the channels within this distance of its channel (µm; `None`: all channels).
    pub snippet_mask_radius_um: Option<f32>,
    /// Principal components per channel: the clustering features are this many times the channels.
    pub npca_per_channel: usize,
    /// Principal components recomputed each time a cluster is examined for splitting.
    pub npca_per_subdivision: usize,
    /// Skip aligning the units' templates to each other in time.
    pub skip_alignment: bool,
    /// Two clusters merge when the dip between them scores below this; higher merges more.
    pub isocut_threshold: f64,
    /// Clusters smaller than this always merge into another.
    pub min_cluster_size: usize,
    /// Pieces the spikes are first divided into before clusters are merged.
    pub k_init: usize,
    /// Most comparison rounds per clustering pass.
    pub max_iterations_per_pass: usize,
    /// Part of the recording scheme 2 trains on (s); `None`: the whole recording.
    pub training_duration_sec: Option<f64>,
    pub training_sampling: TrainingSampling,
    /// Most waveforms of a unit (and of noise) each channel's classifier is trained on.
    pub max_num_snippets_per_training_batch: usize,
    /// Principal components of each channel's classifier; `None`: `max(12, 3 · mask channels)`.
    pub classifier_npca: Option<usize>,
    /// Length of each window processed (s); `None`: `⌈10⁸ / channels⌉` samples (upstream's classification chunk).
    pub classification_chunk_sec: Option<f64>,
    /// Above this many features PCA is randomized (scikit-learn's `covariance_eigh` cap).
    pub pca_exact_cap: usize,
    /// The per-channel classifiers' PCA of at most this many snippets (fewer than their features)
    /// is exact through the snippets' Gram matrix
    /// (`dspk_ops::linalg::TopComponentsOptions::dual_max_rows`; upstream's is exact too, through
    /// scikit-learn's covariance), else randomized. Measured on 2 s × 384 ch: classifiers 42 s →
    /// 13 s. Not used for clustering: there the Gram matrix of thousands of events costs more than
    /// the randomized solver. 0: never.
    pub classifier_dual_max_rows: usize,
    /// Seed of the randomized principal components.
    pub seed: u64,
    /// Independent work on several threads (each with its own device stream): the per-channel
    /// classifiers and the halves of the isosplit6 subdivision. Same result either way; default
    /// `true`.
    pub parallel: bool,
    /// Same input on the same device gives the same spikes: the choices the autotuner makes that change the numbers are
    /// fixed for the run. Off, small differences between runs can change the units.
    pub reproducible: bool,
}

impl Default for Mountainsort5Config {
    fn default() -> Self {
        Self {
            scheme: Scheme::Two,
            do_car: false,
            do_bandpass: true,
            bandpass_low_hz: 300.0,
            bandpass_high_hz: Some(6000.0),
            do_notch: false,
            notch_hz: 60.0,
            notch_q: 30.0,
            do_whiten: true,
            whitening_chunks: 20,
            whitening_chunk_ms: 500.0,
            whitening_epsilon: 1e-16,
            detect_threshold: 5.5,
            detect_sign: -1,
            detect_time_radius_ms: 0.5,
            scheme1_detect_channel_radius_um: Some(150.0),
            phase1_detect_channel_radius_um: Some(200.0),
            phase1_detect_threshold: 5.5,
            phase1_detect_time_radius_ms: 1.5,
            detect_channel_radius_um: Some(50.0),
            snippet_t1: 20,
            snippet_t2: 20,
            snippet_mask_radius_um: Some(250.0),
            npca_per_channel: 3,
            npca_per_subdivision: 10,
            skip_alignment: false,
            isocut_threshold: 2.0,
            min_cluster_size: 10,
            k_init: 200,
            max_iterations_per_pass: 500,
            training_duration_sec: Some(300.0),
            training_sampling: TrainingSampling::Uniform,
            max_num_snippets_per_training_batch: 200,
            classifier_npca: None,
            classification_chunk_sec: None,
            pca_exact_cap: 8000,
            classifier_dual_max_rows: 1024,
            seed: 0,
            parallel: true,
            reproducible: true,
        }
    }
}

impl Mountainsort5Config {
    pub fn pca(&self) -> TopComponentsOptions {
        TopComponentsOptions { exact_cap: self.pca_exact_cap, seed: self.seed, ..Default::default() }
    }

    pub fn clustering(&self) -> ClusteringParams {
        ClusteringParams {
            npca_per_channel: self.npca_per_channel,
            subdivision: SubdivisionOptions {
                npca_per_subdivision: self.npca_per_subdivision,
                isosplit: IsosplitOptions {
                    isocut_threshold: self.isocut_threshold,
                    min_cluster_size: self.min_cluster_size,
                    k_init: self.k_init,
                    max_iterations_per_pass: self.max_iterations_per_pass,
                },
                pca: self.pca(),
                parallel: self.parallel,
            },
            skip_alignment: self.skip_alignment,
            detect_sign: self.detect_sign,
            pca: self.pca(),
        }
    }

    pub fn classifier(&self) -> ClassifierParams {
        ClassifierParams {
            detect_threshold: self.detect_threshold,
            detect_sign: self.detect_sign,
            max_num_snippets_per_training_batch: self.max_num_snippets_per_training_batch,
            classifier_npca: self.classifier_npca,
            // Randomized (module docs of `scheme2`): only the subspace matters to the distances
            pca: TopComponentsOptions { exact_cap: 0, dual_max_rows: self.classifier_dual_max_rows, ..self.pca() },
            parallel: self.parallel,
        }
    }
}

/// Paper and code of MountainSort 5.
pub fn mountainsort5_provenance() -> Provenance {
    Provenance {
        name: "MountainSort 5".into(),
        kind: ProvenanceKind::PortedFromCode,
        paper: Some(Paper {
            title: "A fully automated approach to spike sorting".into(),
            authors: vec!["Chung".into(), "Magland".into(), "Barnett".into(), "Tolosa".into(), "Tooker".into(), "Lee".into(), "Shah".into(), "Felix".into(), "Frank".into(), "Greengard".into()],
            venue: "Neuron".into(),
            year: 2017,
            doi: "10.1016/j.neuron.2017.08.030".into(),
            license: None,
        }),
        code: UpstreamCode {
            url: "https://github.com/flatironinstitute/mountainsort5".into(),
            license: Some("Apache-2.0".into()),
            version: "v0.5.9 (isosplit6: magland/isosplit6)".into(),
        },
        artifacts: Vec::new(),
        notes: "Ported stage by stage from the Apache-2.0 source: detection, masked snippets, PCA, isosplit6 subdivision, median templates and alignment (scheme 1), per-channel classifiers (scheme 2). Preprocessing as SpikeInterface's wrapper (band-pass 300-6000 Hz, global whitening). Our choices are listed in the book.".into(),
    }
}

/// MountainSort 5 over a whole recording ([`run`]).
#[derive(Debug, Clone, Default)]
pub struct Mountainsort5 {
    pub config: Mountainsort5Config,
}

impl Mountainsort5 {
    pub fn new(config: Mountainsort5Config) -> Self {
        Self { config }
    }

    /// Runs MountainSort 5 over `source` on `client`'s device runtime.
    pub fn run(
        &self,
        client: &cubecl::prelude::Client,
        source: &dyn dspk_ops::base::RecordingSource,
        probe: &dspk_synapse::probe::SensorLayout,
    ) -> dspk_ops::base::DspResult<Mountainsort5Result> {
        run(client, source, probe, &self.config, &dspk_ops::base::NoProgress)
    }

    pub fn run_with_progress(
        &self,
        client: &cubecl::prelude::Client,
        source: &dyn dspk_ops::base::RecordingSource,
        probe: &dspk_synapse::probe::SensorLayout,
        progress: &dyn dspk_ops::base::ProgressSink,
    ) -> dspk_ops::base::DspResult<Mountainsort5Result> {
        run(client, source, probe, &self.config, progress)
    }
}

impl Attributed for Mountainsort5 {
    fn provenance(&self) -> Provenance {
        mountainsort5_provenance()
    }
}
