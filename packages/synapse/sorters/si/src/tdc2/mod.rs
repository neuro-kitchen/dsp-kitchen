//! Tridesclous 2 (Garcia & Pouzat's Tridesclous, rewritten in SpikeInterface: `sorters/internal/
//! tridesclous2.py`, MIT, sorter version 2026.01), ported from its source: Bessel band-pass, common
//! median reference, local whitening, `locally_exclusive` detection, local SVD features, iterative
//! splits with SpikeInterface's isosplit, template cleaning and merging, mean templates, the
//! `tdc-peeler` matching and the final merges ([`dspk_synapse`]'s stages), driven by [`runner`].
//!
//! Not yet: motion correction (off by default upstream too). Stages and settings: the book's
//! Tridesclous 2 pages.

pub mod runner;

pub use runner::{TRIDESCLOUS2_SORTER, Tridesclous2Result, run};

use dspk_synapse::provenance::{Attributed, Paper, Provenance, ProvenanceKind, UpstreamCode};

/// Tridesclous 2 settings: SpikeInterface's `_default_params` and the defaults of the components it
/// calls (book: Tridesclous 2 parameters).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Tridesclous2Config {
    /// Bessel band-pass (a high-pass without an upper edge), forward-backward.
    pub do_bandpass: bool,
    /// Lower edge of the band-pass (Hz).
    pub bandpass_low_hz: f64,
    /// Upper edge of the band-pass (Hz), below half the sample rate; `None`: no upper edge (a high-pass).
    pub bandpass_high_hz: Option<f64>,
    /// Order of the Bessel band-pass; higher is steeper.
    pub filter_order: usize,
    /// Common median reference, on recordings of at least `common_reference_min_channels`.
    pub do_common_reference: bool,
    /// Fewest channels a recording needs for the common reference to be used.
    pub common_reference_min_channels: usize,
    /// Whiten the channels (remove the noise they share) before detection.
    pub do_whiten: bool,
    /// Local whitening over this radius (µm); `None`: global.
    pub whitening_radius_um: Option<f32>,
    /// Pieces of the recording, evenly spaced, that whitening is fitted on.
    pub whitening_chunks: usize,
    /// Length of each of those pieces (ms).
    pub whitening_chunk_ms: f64,
    /// Small value added while fitting the whitening, so that near-silent directions are not amplified.
    pub whitening_epsilon: f32,
    /// Pieces of the recording the noise levels are measured on.
    pub noise_chunks: usize,
    /// Length of each piece of the recording the noise levels are measured on (ms).
    pub noise_chunk_ms: f64,
    /// Detection threshold (× noise), for detection and matching.
    pub detect_threshold: f64,
    /// Peaks on channels within this distance (µm) and `detection_exclude_sweep_ms` count as one.
    pub detection_radius_um: f32,
    /// Peaks closer than this in time (ms), on nearby channels, count as one.
    pub detection_exclude_sweep_ms: f64,
    /// Peaks per channel selected for clustering (see `min_n_peaks`).
    pub n_peaks_per_channel: usize,
    /// Fewest peaks selected for clustering when the recording has that many: the larger of this and
    /// `n_peaks_per_channel` × channels is used.
    pub min_n_peaks: usize,
    /// Clustering waveform window before a peak (ms).
    pub clustering_ms_before: f64,
    /// Clustering waveform window after a peak (ms).
    pub clustering_ms_after: f64,
    /// A peak's features use the channels within this distance (µm).
    pub features_radius_um: f32,
    /// Waveform components per channel used as clustering features.
    pub n_svd_components_per_channel: usize,
    /// Peaks the waveform components are learned from.
    pub svd_peaks_fit: usize,
    /// Channels within this distance (µm) are used when a cluster is examined for splitting.
    pub split_radius_um: f32,
    /// Most times a cluster can be split again.
    pub clustering_recursive_depth: usize,
    /// Groups with fewer peaks than this are not split.
    pub min_size_split: usize,
    /// Features a group is reduced to before it is split.
    pub n_pca_features: usize,
    /// Pieces a group is first divided into before clusters are merged (fewer for small groups).
    pub isosplit_n_init: usize,
    /// Clusters smaller than this merge into another, or become noise.
    pub isosplit_min_cluster_size: usize,
    /// Most comparison rounds per clustering pass.
    pub isosplit_max_iterations_per_pass: usize,
    /// Two clusters merge when the dip between them scores below this; higher merges more.
    pub isocut_threshold: f64,
    /// While clustering, a template keeps the channels whose peak-to-peak is at least this many times the noise.
    pub clustering_sparsify_threshold: f64,
    /// While clustering, templates without a channel whose peak-to-peak is at least this many times the noise are
    /// removed.
    pub clustering_min_snr: f64,
    /// Clusters with template similarity above this (0 to 1) are merged.
    pub merge_similarity: f64,
    /// Time shifts tried each way when templates are compared (ms).
    pub merge_similarity_lag_ms: f64,
    /// Clusters firing less than this are removed (spikes per second).
    pub min_firing_rate: f64,
    /// Matching templates' window before a peak (ms).
    pub ms_before: f64,
    /// Matching templates' window after a peak (ms).
    pub ms_after: f64,
    /// A matching template uses the channels within this distance of its unit (µm).
    pub template_radius_um: f32,
    /// A matching template keeps the channels whose peak-to-peak is at least this many times the noise.
    pub template_sparsify_threshold: f64,
    /// Matching templates without a channel whose peak-to-peak is at least this many times the noise are removed.
    pub template_min_snr_ptp: f64,
    /// Templates whose trough is further than this from where the peak should be are removed (ms).
    pub template_max_jitter_ms: f64,
    /// Matching: peaks closer than this in time (ms), on nearby channels, count as one.
    pub peeler_exclude_sweep_ms: f64,
    /// Matching: peaks on channels within this distance (µm) count as one.
    pub peeler_detection_radius_um: f32,
    /// Matching: units whose main channel is within this distance of a peak (µm) are tried for it.
    pub peeler_cluster_radius_um: f32,
    /// Matching: peaks within this distance (µm) are fitted together.
    pub peeler_amplitude_fitting_radius_um: f32,
    /// Matching: time shifts tried each way around a peak (samples).
    pub peeler_sample_shift: usize,
    /// Matching: part of the template before its peak used to choose the unit (ms).
    pub peeler_ms_before: f64,
    /// Matching: part of the template after its peak used to choose the unit (ms).
    pub peeler_ms_after: f64,
    /// Matching: most rounds with the fast detector; each subtracts the spikes it found and looks again.
    pub peeler_max_loop: usize,
    /// Matching: spikes with a smaller amplitude are dropped (1 is the template's own size).
    pub peeler_amplitude_min: f64,
    /// Matching: spikes with a larger amplitude are kept with amplitude 1 and not subtracted.
    pub peeler_amplitude_max: f64,
    /// Matching: a last round with a more sensitive detector, for small spikes.
    pub peeler_fine_detector: bool,
    /// Pieces of the recording the fine detector's thresholds are fitted on.
    pub fine_detector_chunks: usize,
    /// Merge units at the end that look alike and do not fire as separate cells would.
    pub final_merges: bool,
    /// Furthest apart (µm) two units' locations may be to merge.
    pub final_merge_max_distance_um: f64,
    /// Merged units drop spikes closer than this (ms).
    pub final_merge_censor_ms: f64,
    /// Units merge only when their channels overlap (intersection / union) at least this much.
    pub final_merge_sparsity_overlap: f64,
    /// Length of each window processed (s).
    pub chunk_sec: f64,
    /// Seed of the peak selection and of the clustering.
    pub seed: u64,
    /// Same input on the same device gives the same spikes: the choices the autotuner makes that change the numbers are
    /// fixed for the run. Off, small differences between runs can change the units.
    pub reproducible: bool,
}

impl Default for Tridesclous2Config {
    fn default() -> Self {
        Self {
            do_bandpass: true,
            bandpass_low_hz: 150.0,
            bandpass_high_hz: Some(6000.0),
            filter_order: 2,
            do_common_reference: true,
            common_reference_min_channels: 32,
            do_whiten: true,
            whitening_radius_um: Some(100.0),
            whitening_chunks: 20,
            whitening_chunk_ms: 500.0,
            whitening_epsilon: 1e-16,
            noise_chunks: 20,
            noise_chunk_ms: 500.0,
            detect_threshold: 5.0,
            detection_radius_um: 150.0,
            detection_exclude_sweep_ms: 1.5,
            n_peaks_per_channel: 5000,
            min_n_peaks: 20_000,
            clustering_ms_before: 0.5,
            clustering_ms_after: 1.5,
            features_radius_um: 120.0,
            n_svd_components_per_channel: 5,
            svd_peaks_fit: 5000,
            split_radius_um: 60.0,
            clustering_recursive_depth: 3,
            min_size_split: 25,
            n_pca_features: 6,
            isosplit_n_init: 15,
            isosplit_min_cluster_size: 10,
            isosplit_max_iterations_per_pass: 500,
            isocut_threshold: 2.0,
            clustering_sparsify_threshold: 1.5,
            clustering_min_snr: 3.5,
            merge_similarity: 0.8,
            merge_similarity_lag_ms: 0.5,
            min_firing_rate: 0.1,
            ms_before: 1.0,
            ms_after: 2.5,
            template_radius_um: 100.0,
            template_sparsify_threshold: 1.5,
            template_min_snr_ptp: 3.5,
            template_max_jitter_ms: 0.2,
            peeler_exclude_sweep_ms: 0.8,
            peeler_detection_radius_um: 80.0,
            peeler_cluster_radius_um: 150.0,
            peeler_amplitude_fitting_radius_um: 150.0,
            peeler_sample_shift: 2,
            peeler_ms_before: 0.5,
            peeler_ms_after: 0.8,
            peeler_max_loop: 2,
            peeler_amplitude_min: 0.7,
            peeler_amplitude_max: 1.4,
            peeler_fine_detector: true,
            fine_detector_chunks: 5,
            final_merges: true,
            final_merge_max_distance_um: 50.0,
            final_merge_censor_ms: 3.0,
            final_merge_sparsity_overlap: 0.5,
            chunk_sec: 1.0,
            seed: 0,
            reproducible: true,
        }
    }
}

/// Paper and code of Tridesclous 2.
pub fn tridesclous2_provenance() -> Provenance {
    Provenance {
        name: "Tridesclous 2".into(),
        kind: ProvenanceKind::PortedFromCode,
        paper: Some(Paper {
            title: "SpikeInterface, a unified framework for spike sorting".into(),
            authors: vec!["Buccino".into(), "Hurwitz".into(), "Garcia".into(), "Magland".into(), "Siegle".into(), "Hurwitz".into(), "Hennig".into()],
            venue: "eLife".into(),
            year: 2020,
            doi: "10.7554/eLife.61834".into(),
            license: None,
        }),
        code: UpstreamCode {
            url: "https://github.com/SpikeInterface/spikeinterface".into(),
            license: Some("MIT".into()),
            version: "sorter 2026.01 (main f08c987)".into(),
        },
        artifacts: Vec::new(),
        notes: "Ported from SpikeInterface's tridesclous2 and sortingcomponents (Tridesclous by Samuel Garcia and Christophe Pouzat has no dedicated paper; SpikeInterface is cited). Not yet: motion correction (off by default upstream). Upstream quirks kept are listed in the book.".into(),
    }
}

/// Tridesclous 2 over a whole recording ([`run`]).
#[derive(Debug, Clone, Default)]
pub struct Tridesclous2 {
    pub config: Tridesclous2Config,
}

impl Tridesclous2 {
    pub fn new(config: Tridesclous2Config) -> Self {
        Self { config }
    }

    pub fn run(
        &self,
        client: &cubecl::prelude::Client,
        source: &dyn dspk_ops::base::RecordingSource,
        probe: &dspk_synapse::probe::SensorLayout,
    ) -> dspk_ops::base::DspResult<Tridesclous2Result> {
        run(client, source, probe, &self.config, &dspk_ops::base::NoProgress)
    }
}

impl Attributed for Tridesclous2 {
    fn provenance(&self) -> Provenance {
        tridesclous2_provenance()
    }
}
