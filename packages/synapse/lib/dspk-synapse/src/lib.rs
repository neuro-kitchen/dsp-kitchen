//! Neural spike detection, spatial deduplication, waveform alignment, feature extraction,
//! localization, drift estimation, kriging, clustering, template matching, correlograms,
//! Allen/IBL quality metrics, sorter comparison, and neural frequency bands.
//!
//! Recording and sorting file formats (NWB, SpikeGLX, mtscomp, Phy, `.sorting.zarr`) and probe
//! geometry (layouts, presets, nearest-site queries) are in [`io`] and [`probe`].
//!
//! # Where things are
//!
//! | Step | Module | Start with |
//! |---|---|---|
//! | Spikes, snippets, templates, sortings (the types) | [`types`] | [`SpikeEvent`], [`WaveformTemplate`], [`SortingOutput`] |
//! | Find spikes | [`detection`] | [`detect_spikes_threshold`], [`deduplicate_spikes_spatial`] |
//! | Whole recordings, bounded memory | [`detection::recording`] | [`StreamingDetector`] |
//! | Cut waveforms | [`extraction`] | [`extract_snippets`] |
//! | Features | [`features`] | [`PcaFeatureEmbedder`] |
//! | Positions and drift | [`spatial`] | [`PeakLocalizer`] implementations |
//! | Cluster into units | [`clustering`] | k-means, GMM, HDBSCAN, bipartite modularity; split, auto-merge |
//! | Match templates | [`matching`] | matching pursuit, circus-omp, tdc peeler |
//! | Templates: similarity, cleaning, merging | [`templates`] | [`template_similarity`] |
//! | Quality and comparison | [`metrics`] | ISI violations, presence, amplitude cutoff; sorter agreement |
//! | Curate a sorting | [`curation`] | [`curation::SortingData`], [`curation::Curation`], [`curation::apply`] |
//! | Recordings, sortings on disk | [`io`] | [`io::open`], [`io::sorting`] (Phy, Zarr, NWB) |
//! | Probes: presets, wiring, neighbours | [`probe`] | [`probe::SensorLayout`], [`probe::precompute_knn_table`] |
//! | HD-EMG: decomposition, conduction velocity | [`emg`] | [`ConvolutiveBssDecomposer`] |
//! | The sorter crates' contract | [`sorter`] | [`sorter::Sorter`] |
//!
//! Complete sorters are separate crates, one per upstream project, each under its upstream's
//! licence: `dspk-sorter-kilosort` (Kilosort4, EMUsort), `dspk-sorter-ms5` (MountainSort 5),
//! `dspk-sorter-si` (SpyKING CIRCUS 2, Tridesclous 2). Pretrained models: `dspk-synapse-ml`.
//!
//! # Example
//!
//! Detect threshold crossings, then keep one spike per event: a spike seen on neighbouring
//! channels is one spike, assigned to the channel where it is largest.
//!
//! ```
//! use dspk_synapse::probe::{Position3D, SensorLayout, SensorSite};
//! use dspk_synapse::{deduplicate_spikes_spatial, detect_spikes_threshold, SpikePolarity, ThresholdSpikeDetector};
//!
//! // 4 channels on a line, 20 µm apart
//! let sites = (0..4).map(|c| SensorSite::new(c, Position3D::new(0.0, 20.0 * c as f32, 0.0), 0)).collect();
//! let layout = SensorLayout::new("linear", sites);
//!
//! // Small noise, and one spike at sample 500: −80 µV on channel 1, −40 µV on its neighbour
//! let (channels, samples) = (4, 1_000);
//! let mut x: Vec<f32> = (0..channels * samples).map(|i| ((i * 7_919) % 200) as f32 / 100.0 - 1.0).collect();
//! x[samples + 500] = -80.0;
//! x[2 * samples + 500] = -40.0;
//!
//! // Troughs below −5 σ (σ per channel, from the median absolute deviation), ≥ 1 ms apart at 30 kHz
//! let settings = ThresholdSpikeDetector::new(5.0, 1.0, SpikePolarity::Negative);
//! let crossings = detect_spikes_threshold(&x, channels, samples, 30_000.0, &settings);
//! assert_eq!(crossings.len(), 2); // the same spike, on two channels
//!
//! // Crossings within 50 µm and 10 samples of a larger one belong to it
//! let spikes = deduplicate_spikes_spatial(&crossings, &layout, 50.0, 10);
//! assert_eq!(spikes.len(), 1);
//! assert_eq!(spikes[0].primary_channel, 1);
//! assert_eq!(spikes[0].participating_channels, vec![1, 2]);
//! ```

#[cfg(feature = "hub")]
pub mod catalog;
pub mod clustering;
pub mod curation;
pub mod detection;
pub mod emg;
pub mod extraction;
pub mod features;
pub mod io;
pub mod matching;
pub mod metrics;
pub mod probe;
pub mod provenance;
pub mod sorter;
pub mod spatial;
pub mod templates;
pub mod types;

pub use clustering::{
    DensityPeaksOptions, DensityPeaksResult, GmmClusterer, GmmCovarianceKind, GmmResult, KdeMergeOptions,
    KdeMergeResult, cluster_density_peaks, cluster_gmm_bic, cluster_kde_merge,
};
pub use detection::recording::{
    SINC_RESAMPLE_MARGIN, StreamingDetectionConfig, StreamingDetectionResult, StreamingDetector,
};
pub use detection::{
    AdaptiveThresholdDetector, DedupNeighbours, DistanceRule, MatchedFilterSpikeDetector, NeoSpikeDetector,
    SpikePolarity, SpikeSpacing, ThresholdSpikeDetector, canonical_biphasic_prototype, compute_neo_energy,
    deduplicate_spikes_spatial, deduplicate_spikes_spatial_device, detect_spikes_matched_filter, detect_spikes_neo,
    detect_spikes_threshold, detect_spikes_threshold_with_sigma, detection_heights, estimate_noise_std,
    execute_detect_spikes_in_vram,
};
pub use dspk_ops::events::average::{BatchTemplateStats, execute_reduce_templates_in_vram};
pub use emg::{
    ConductionVelocityEstimate, ConvolutiveBssDecomposer, MotorUnitPulseTrain, estimate_hdemg_conduction_velocity,
};
pub use extraction::{
    execute_extract_sinc_in_vram, extract_snippet_batch, extract_snippets, extract_snippets_single_channel,
    read_snippets,
};
pub use features::{
    PcaFeatureEmbedder, PpcaFeatureEmbedder, SpikeMorphology, WaveletFeatureEmbedder, compute_haar_dwt,
    compute_morphology, extract_waveform_pca,
};
pub use io::sorting::{
    fill_similarity, load_nwb_units, load_phy_folder, load_sorting, load_sorting_zarr, load_spikes, save_nwb_units,
    save_phy_folder, save_sorting, save_sorting_zarr,
};
pub use matching::{MatchingPursuitMatcher, match_spikes_matching_pursuit};
pub use metrics::{
    AmplitudeCutoffOptions, BurstEpoch, Correlogram, FiringRateCurve, IsiMetrics, MepMetrics, PairwiseTrainMatch,
    PsthResult, QualityCriteria, SortingComparison, StimulusTriggeredAverage, UnitMatchSummary, compare_sortings,
    compare_spike_trains, compute_amplitude_cutoff, compute_autocorrelogram, compute_crosscorrelogram, compute_d_prime,
    compute_instantaneous_firing_rate, compute_isi_histogram, compute_isi_violations, compute_isolation_distance,
    compute_llobet_contamination, compute_presence_ratio, compute_psth, compute_silhouette_score, compute_snr,
    compute_stimulus_triggered_average, count_refractory_violations, detect_burst_epochs, quantify_mep,
};
pub use provenance::{ArtifactSource, Attributed, Paper, Provenance, ProvenanceKind, UpstreamCode};
pub use spatial::{
    CenterOfMassLocalizer, DipoleEstimate, DipoleLocalizer, DriftEstimate, GridConvolutionLocalizer,
    KRIGING_REGULARIZATION, MonopolarTriangulator, NonRigidDriftEstimate, TraceKriging, compute_kriging_weight_matrix,
    correct_snippet_batch_drift_kriging, correct_traces_drift_kriging, estimate_nonrigid_drift, estimate_rigid_drift,
    localize_spike_center_of_mass, localize_spike_dipole, localize_spike_grid_convolution, localize_spike_monopolar,
};
pub use templates::{TemplateAccumulator, UnitTemplateAccumulator};
pub use templates::{compute_template_similarity_matrix, suggest_template_merges, template_similarity};
pub use types::{
    DeduplicatedSpike, FeatureEmbedder, MatchedSpike, NeuralBand, PeakLocalizer, RecordingMeta, SnippetBatch,
    SortedUnit, SortingOutput, SpikeDetector, SpikeEvent, SpikeMatcher, UnitQualityLabel, WaveformDenoiser,
    WaveformSnippet, WaveformTemplate, compute_mean_template, dense_waveform, pack_templates, unpack_template,
};
