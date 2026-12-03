//! SpyKING CIRCUS 2 (Yger et al., eLife 2018, for SpyKING CIRCUS; SpikeInterface's
//! `sorters/internal/spyking_circus2.py`, MIT, sorter version 2025.12), ported from its source:
//! Bessel band-pass, common median reference, local whitening, matched-filtering detection,
//! uniform peak selection, local SVD features, iterative HDBSCAN splits, template cleaning and
//! merging, circus-omp matching ([`dspk_synapse`]'s stages), driven by [`runner`].
//!
//! Not yet: motion correction (upstream's default on dense probes: S10). Stages and settings: the
//! book's SpyKING CIRCUS 2 pages.

pub mod runner;

pub use runner::{SPYKINGCIRCUS2_SORTER, Spykingcircus2Result, run};

use dspk_synapse::provenance::{Attributed, Paper, Provenance, ProvenanceKind, UpstreamCode};

/// SpyKING CIRCUS 2 settings: SpikeInterface's `_default_params` and the defaults of the components
/// it calls (book: SpyKING CIRCUS 2 parameters).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Spykingcircus2Config {
    /// Waveform window before a peak (ms).
    pub ms_before: f64,
    /// Waveform window after a peak (ms).
    pub ms_after: f64,
    /// Feature neighbourhood (µm); detection uses half of it.
    pub radius_um: f32,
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
    /// Detection threshold (× noise; matched filtering: × the filtered rows' noise).
    pub detect_threshold: f64,
    /// Peaks the detection prototype is the median of.
    pub prototype_peaks: usize,
    /// Chunks the matched filter's thresholds are fitted on.
    pub matched_filter_chunks: usize,
    /// Peaks clustered: `max(min_n_peaks, n_peaks_per_channel · channels)`.
    pub n_peaks_per_channel: usize,
    /// Fewest peaks selected for clustering when the recording has that many: the larger of this and
    /// `n_peaks_per_channel` × channels is used.
    pub min_n_peaks: usize,
    /// Waveform components per channel used as clustering features.
    pub svd_components: usize,
    /// Peaks the waveform components are learned from.
    pub svd_peaks_fit: usize,
    /// Channels within this distance (µm) are used when a cluster is examined for splitting.
    pub split_radius_um: f32,
    /// Most times a cluster can be split again.
    pub split_depth: usize,
    /// Smallest cluster HDBSCAN makes; groups under twice this are not split.
    pub min_cluster_size: usize,
    /// Features a group is reduced to before it is split.
    pub split_pca_features: usize,
    /// A template keeps the channels whose peak-to-peak is at least this many times the noise.
    pub sparsify_threshold: f64,
    /// Templates without a channel whose peak-to-peak is at least this many times the noise are removed.
    pub min_snr: f64,
    /// Templates whose trough is further than this from where the peak should be are removed (ms).
    pub max_jitter_ms: f64,
    /// Templates whose waveforms vary more than this many times the noise, on average over their channels, are removed.
    pub mean_sd_ratio_threshold: f64,
    /// Clusters with template similarity above this (0 to 1) are merged.
    pub merge_similarity: f64,
    /// Time shifts tried each way when templates are compared (samples).
    pub merge_num_shifts: usize,
    /// Clusters firing less than this are removed (spikes per second).
    pub min_firing_rate: f64,
    /// Matched spikes need an amplitude above this (1 is the template's own size).
    pub omp_min_amplitude: f32,
    /// Matching of a window stops after this many rounds that find nothing new.
    pub omp_max_failures: usize,
    /// Components each template is compressed to for matching; more is closer to the template and slower.
    pub omp_rank: usize,
    /// Spikes closer than this many template widths are fitted together.
    pub omp_vicinity: usize,
    /// Final cleaning (`auto_merge_units`, cross-contamination presets).
    pub final_merges: bool,
    /// Furthest apart (µm) two units' locations may be to merge.
    pub final_merge_max_distance_um: f64,
    /// Merged trains drop spikes closer than this (ms).
    pub final_merge_censor_ms: f64,
    /// Units merge only when their channels overlap (intersection / union) at least this much.
    pub final_merge_sparsity_overlap: f64,
    /// Template similarity lag each side (ms).
    pub final_merge_max_lag_ms: f64,
    /// Window length (s): SpikeInterface's chunk.
    pub chunk_sec: f64,
    /// Seed of the window order and of the peak selection.
    pub seed: u64,
    /// Same input on the same device gives the same spikes: the choices the autotuner makes that change the numbers are
    /// fixed for the run. Off, small differences between runs can change the units.
    pub reproducible: bool,
}

impl Default for Spykingcircus2Config {
    fn default() -> Self {
        Self {
            ms_before: 0.5,
            ms_after: 1.5,
            radius_um: 100.0,
            do_bandpass: true,
            bandpass_low_hz: 150.0,
            bandpass_high_hz: Some(7000.0),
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
            prototype_peaks: 10_000,
            matched_filter_chunks: 5,
            n_peaks_per_channel: 5000,
            min_n_peaks: 100_000,
            svd_components: 5,
            svd_peaks_fit: 5000,
            split_radius_um: 75.0,
            split_depth: 3,
            min_cluster_size: 20,
            split_pca_features: 3,
            sparsify_threshold: 1.0,
            min_snr: 5.0,
            max_jitter_ms: 0.2,
            mean_sd_ratio_threshold: 3.0,
            merge_similarity: 0.8,
            merge_num_shifts: 3,
            min_firing_rate: 0.1,
            omp_min_amplitude: 0.6,
            omp_max_failures: 5,
            omp_rank: 5,
            omp_vicinity: 2,
            final_merges: true,
            final_merge_max_distance_um: 50.0,
            final_merge_censor_ms: 3.0,
            final_merge_sparsity_overlap: 0.5,
            final_merge_max_lag_ms: 0.1,
            chunk_sec: 1.0,
            seed: 42,
            reproducible: true,
        }
    }
}

/// Paper and code of SpyKING CIRCUS 2.
pub fn spykingcircus2_provenance() -> Provenance {
    Provenance {
        name: "SpyKING CIRCUS 2".into(),
        kind: ProvenanceKind::PortedFromCode,
        paper: Some(Paper {
            title: "A spike sorting toolbox for up to thousands of electrodes validated with ground truth recordings in vitro and in vivo".into(),
            authors: vec!["Yger".into(), "Spampinato".into(), "Esposito".into(), "Lefebvre".into(), "Deny".into(), "Gardella".into(), "Stimberg".into(), "Jetter".into(), "Zeck".into(), "Picaud".into(), "Duebel".into(), "Marre".into()],
            venue: "eLife".into(),
            year: 2018,
            doi: "10.7554/eLife.34518".into(),
            license: None,
        }),
        code: UpstreamCode {
            url: "https://github.com/SpikeInterface/spikeinterface".into(),
            license: Some("MIT".into()),
            version: "sorter 2025.12 (main f08c987)".into(),
        },
        artifacts: Vec::new(),
        notes: "Ported from SpikeInterface's spyking_circus2 and sortingcomponents, including the final auto_merge_units cleaning. Not yet: motion correction. Upstream quirks kept (template similarity fill, merge lag sign) are listed in the book.".into(),
    }
}

/// SpyKING CIRCUS 2 over a whole recording ([`run`]).
#[derive(Debug, Clone, Default)]
pub struct Spykingcircus2 {
    pub config: Spykingcircus2Config,
}

impl Spykingcircus2 {
    pub fn new(config: Spykingcircus2Config) -> Self {
        Self { config }
    }

    pub fn run(
        &self,
        client: &cubecl::prelude::Client,
        source: &dyn dspk_ops::base::RecordingSource,
        probe: &dspk_synapse::probe::SensorLayout,
    ) -> dspk_ops::base::DspResult<Spykingcircus2Result> {
        run(client, source, probe, &self.config, &dspk_ops::base::NoProgress)
    }
}

impl Attributed for Spykingcircus2 {
    fn provenance(&self) -> Provenance {
        spykingcircus2_provenance()
    }
}
