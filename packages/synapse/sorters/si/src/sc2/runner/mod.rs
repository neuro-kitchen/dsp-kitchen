//! SpyKING CIRCUS 2 over a whole recording (`spyking_circus2.py` `_run_from_folder`), halo windows
//! through the device as the other runners.
//!
//! 1. **Preprocessing**: Bessel band-pass, common median reference (≥ 32 channels), whitening
//!    (local by radius) fitted on evenly spaced chunks (upstream: random chunks); noise levels: the
//!    mean over chunks of each channel's median absolute deviation.
//! 2. **Prototype**: `locally_exclusive` peaks (radius `radius_um / 2`, sweep `max(ms_before,
//!    ms_after)`) over windows in a seeded shuffled order until `prototype_peaks`, their own-channel
//!    waveforms, a uniform subset, [`fn@prototype`].
//! 3. **Detection**: [`MatchedFilter`] over windows in a seeded shuffled order until `max(min_n_peaks,
//!    n_peaks_per_channel · channels)` peaks (upstream stops after that many peaks over shuffled
//!    chunks the same way), sorted by sample; a uniform selection of that many.
//! 4. **Features**: the local SVD fitted on `svd_peaks_fit` of them ([`LocalSvd::fit_rows`]), every
//!    selected peak transformed in its window.
//! 5. **Clustering** (iterative HDBSCAN): [`split_clusters`] from the peak channels, templates from
//!    the features, [`clean_templates`], [`merge_by_similarity`]; then upstream's sorter does
//!    templates, cleaning and [`remove_small_clusters`] again.
//! 6. **Matching**: [`CircusOmp`] per window (`chunk_sec` + margins), the window's spikes kept; the
//!    products on the device a batch of windows at a time, their pursuits in parallel on the host.
//! 7. **Final cleaning** ([`merge_units`], `final_merges`): units merged by template similarity and
//!    cross-contamination, merged trains censored.
//!
//! Spike amplitudes are the matching's amplitude times the template's trough on its main channel
//! (whitened units); locations that channel's position.

use cubecl::prelude::Client;
use cubecl::server::Handle;
use dspk_ops::base::progress::Stages;
use dspk_ops::base::{DspError, DspResult, HaloWindow, ProgressSink, RecordingSource};
use dspk_ops::core::buffer;
use dspk_ops::stages::windows::{snippet_fits, spread_windows};
use dspk_ops::stages::{Stage, StageChain};
use dspk_synapse::clustering::{
    AutoMergeOptions, HdbscanOptions, SparseFeatures, SplitOptions, SubsampleOptions, cluster_hdbscan, split_clusters,
    subsample_peaks,
};
use dspk_synapse::detection::{LocallyExclusiveDetector, MatchedFilter, MatchedFilterOptions, SpikePolarity};
use dspk_synapse::extraction::prototype;
use dspk_synapse::matching::{CircusOmp, OmpOptions};
use dspk_synapse::probe::{SensorLayout, check_channel_count, positions_xy};
use dspk_synapse::sorter::result::SorterResult;
use dspk_synapse::templates::{
    CleanOptions, Templates, clean_templates, merge_by_similarity, remove_small_clusters, templates_from_svd,
};
use dspk_synapse::types::SortingOutput;

use super::Spykingcircus2Config;
use crate::shared::PeakWaveforms;
use crate::shared::features::{FeatureSettings, PeakFeatures, SelectedPeaks, peak_features};
use crate::shared::final_merge::merge_units;
use crate::shared::preprocessing::{
    self, Chunks, FilterSettings, Preprocessed, PreprocessingSettings, WhiteningSettings,
};
use crate::shared::result::{UnitsView, main_channels};
use crate::shared::window_matching::{MatchedSpikes, match_windows};

/// Sorter name in [`SortingOutput`].
pub const SPYKINGCIRCUS2_SORTER: &str = "spykingcircus2";

pub const STAGE_PREPROCESSING: &str = "Fitting preprocessing";
pub const STAGE_PROTOTYPE: &str = "Learning the prototype";
pub const STAGE_DETECTION: &str = "Detecting spikes";
pub const STAGE_FEATURES: &str = "Computing features";
pub const STAGE_CLUSTERING: &str = "Clustering";
pub const STAGE_MATCHING: &str = "Matching templates";
pub const STAGE_MERGING: &str = "Merging units";

/// A SpyKING CIRCUS 2 run.
#[derive(Debug, Clone)]
pub struct Spykingcircus2Result {
    pub sample_rate_hz: f64,
    pub total_samples: u64,
    pub n_units: usize,
    pub spike_samples: Vec<u64>,
    pub spike_units: Vec<u32>,
    /// The matching's amplitude (a scale of the template).
    pub spike_scalings: Vec<f32>,
    pub templates: Templates,
    pub nbefore: usize,
    pub noise_levels: Vec<f64>,
    pub prototype: Vec<f32>,
    /// Units merged by the final cleaning.
    pub final_merges: usize,
    /// Peaks detected / clustered.
    pub detected: usize,
    pub selected: usize,
    pub positions: Vec<[f32; 2]>,
    pub pipeline: StageChain,
}

impl Spykingcircus2Result {
    /// Main channel of each unit: its template's deepest trough.
    pub fn main_channels(&self) -> Vec<usize> {
        main_channels(&self.templates)
    }

    /// The sorter-independent result ([`SorterResult`]).
    pub fn sorter_result(&self) -> SorterResult {
        UnitsView {
            sorter: SPYKINGCIRCUS2_SORTER,
            sample_rate_hz: self.sample_rate_hz,
            total_samples: self.total_samples,
            spike_samples: &self.spike_samples,
            spike_units: &self.spike_units,
            spike_scalings: &self.spike_scalings,
            templates: &self.templates,
            positions: &self.positions,
        }
        .sorter_result()
    }

    pub fn to_sorting_output(&self, probe: Option<SensorLayout>) -> SortingOutput {
        self.sorter_result().to_sorting_output(probe)
    }
}

/// The filter chain of `cfg` (Bessel band-pass, common median reference on enough channels).
pub fn filter_stages(cfg: &Spykingcircus2Config, channels: usize) -> Vec<Stage> {
    FilterSettings {
        band: cfg.do_bandpass.then_some((cfg.bandpass_low_hz, cfg.bandpass_high_hz)),
        order: cfg.filter_order,
        common_reference_min_channels: cfg.do_common_reference.then_some(cfg.common_reference_min_channels),
    }
    .stages(channels)
}

/// A seeded shuffle of `0..n` (Fisher–Yates on splitmix64).
pub(crate) fn shuffled(n: usize, seed: u64) -> Vec<usize> {
    let mut v: Vec<usize> = (0..n).collect();
    let mut state = seed;
    for i in (1..n).rev() {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        let j = ((z ^ (z >> 31)) % (i as u64 + 1)) as usize;
        v.swap(i, j);
    }
    v
}

/// Runs SpyKING CIRCUS 2 (module docs).
pub fn run(
    client: &Client,
    source: &dyn RecordingSource,
    probe: &SensorLayout,
    cfg: &Spykingcircus2Config,
    progress: &dyn ProgressSink,
) -> DspResult<Spykingcircus2Result> {
    // Held for the whole run, on this thread
    let _pinned = cfg.reproducible.then(dspk_ops::base::compute::pin_tuned_choices);
    let info = source.info();
    let (channels, total, fs) = (info.channel_count(), info.samples, info.sample_rate_hz());
    check_channel_count(probe, channels)?;
    let positions = positions_xy(probe);
    let ms = |v: f64| (v * fs / 1000.0) as usize;
    let (nbefore, nafter) = (ms(cfg.ms_before), ms(cfg.ms_after));
    let width = nbefore + nafter;
    if total < (4 * width) as u64 {
        return Err(DspError::InvalidConfig(format!("{total} samples: too short for {width}-sample waveforms")));
    }
    let sweep = ms(cfg.ms_before.max(cfg.ms_after));
    let names = [
        (STAGE_PREPROCESSING, "chunks"),
        (STAGE_PROTOTYPE, "windows"),
        (STAGE_DETECTION, "windows"),
        (STAGE_FEATURES, "windows"),
        (STAGE_CLUSTERING, "steps"),
        (STAGE_MATCHING, "windows"),
        (STAGE_MERGING, "steps"),
    ];
    let stages = Stages::new(progress, &names);

    // 1. Preprocessing
    stages.report(STAGE_PREPROCESSING, 0, cfg.whitening_chunks as u64);
    let settings = PreprocessingSettings {
        filters: filter_stages(cfg, channels),
        whitening: cfg.do_whiten.then(|| WhiteningSettings {
            radius_um: cfg.whitening_radius_um,
            epsilon: cfg.whitening_epsilon,
            chunks: Chunks { count: cfg.whitening_chunks, samples: ms(cfg.whitening_chunk_ms) as u64 },
        }),
        noise: Chunks { count: cfg.noise_chunks, samples: ms(cfg.noise_chunk_ms) as u64 },
        window: ((cfg.chunk_sec * fs) as u64).max(1),
        margin: (3 * width + sweep + 2) as u64,
    };
    let Preprocessed { mut device, pipeline, noise_levels, windows, halos } =
        preprocessing::fit(client, source, &positions, settings, |done, n| {
            stages.report(STAGE_PREPROCESSING, done, n);
        })?;
    let order: Vec<HaloWindow> = shuffled(windows.len(), cfg.seed).into_iter().map(|i| windows[i].clone()).collect();
    let n_windows = windows.len() as u64;

    // 2. Prototype
    let detector = LocallyExclusiveDetector::new(
        client,
        &positions,
        &noise_levels,
        cfg.detect_threshold,
        cfg.radius_um / 2.0,
        sweep,
        SpikePolarity::Negative,
    );
    let mut waves = PeakWaveforms::new(&positions, 0.0, nbefore, nafter);
    let mut scanned = 0u64;
    device.for_each_while(&order, |w, prepared| {
        let peaks = detector.detect(client, prepared, w.read_len(), w.valid_local.clone(), w.read_global.start);
        let (s, c): (Vec<u32>, Vec<u32>) = peaks
            .iter()
            .map(|p| ((p.sample_index - w.read_global.start) as u32, p.channel_id as u32))
            .filter(|&(s, _)| snippet_fits(s as usize, nbefore, nafter, w.read_len()))
            .unzip();
        waves.extract(client, prepared, w.read_len(), &s, &c);
        scanned += 1;
        stages.report(STAGE_PROTOTYPE, scanned, n_windows);
        Ok(waves.len() < cfg.prototype_peaks)
    })?;
    stages.report(STAGE_PROTOTYPE, n_windows, n_windows);
    if waves.is_empty() {
        return Err(DspError::InvalidConfig("no peak reached the detection threshold".into()));
    }
    let rows: Vec<f32> = (0..waves.len()).flat_map(|i| waves.row(i).to_vec()).collect();
    let chosen = subsample_peaks(
        &vec![0u64; waves.len()],
        &vec![0usize; waves.len()],
        &SubsampleOptions { n_peaks: cfg.prototype_peaks, per_channel: false, seed: cfg.seed },
    );
    let chosen_rows: Vec<f32> = chosen.iter().flat_map(|&i| rows[i * width..(i + 1) * width].iter().copied()).collect();
    let proto = prototype(&chosen_rows, width, nbefore);
    drop(waves);

    // 3. Detection
    let mf_opts = MatchedFilterOptions {
        detect_threshold: cfg.detect_threshold,
        exclude_sweep: sweep,
        radius_um: cfg.radius_um / 2.0,
        ..Default::default()
    };
    let mut mf = MatchedFilter::new(client, &positions, &proto, nbefore, mf_opts);
    let mut threshold_chunks: Vec<(Handle, usize)> = Vec::new();
    let mf_windows = spread_windows(total, cfg.matched_filter_chunks, ms(500.0) as u64, halos);
    device.for_each_while(&mf_windows, |w, prepared| {
        // Crop the valid part directly on the device instead of downloading and re-uploading
        let v = w.valid_len();
        let part = buffer::empty::<f32>(client, channels * v);
        dspk_ops::core::layout::crop_rows::<f32>(
            client,
            prepared,
            &part,
            channels,
            w.read_len(),
            w.valid_local.start,
            v,
        );
        threshold_chunks.push((part, v));
        Ok(true)
    })?;
    mf.fit_thresholds(client, &threshold_chunks);
    drop(threshold_chunks);
    let n_peaks = cfg.min_n_peaks.max(cfg.n_peaks_per_channel * channels);
    let mut peaks = Vec::new();
    let mut scanned = 0u64;
    device.for_each_while(&order, |w, prepared| {
        peaks.extend(mf.detect(client, prepared, w.read_len(), w.valid_local.clone(), w.read_global.start));
        scanned += 1;
        stages.report(STAGE_DETECTION, scanned, n_windows);
        Ok(peaks.len() < n_peaks)
    })?;
    stages.report(STAGE_DETECTION, n_windows, n_windows);
    peaks.sort_by_key(|p| (p.sample, p.channel));
    let detected = peaks.len();
    let all_samples: Vec<u64> = peaks.iter().map(|p| p.sample).collect();
    let all_channels: Vec<usize> = peaks.iter().map(|p| p.channel as usize).collect();
    let peaks = SelectedPeaks::uniform(&all_samples, &all_channels, n_peaks, cfg.seed);
    let selected = peaks.len();
    if selected == 0 {
        return Err(DspError::InvalidConfig("no peak detected".into()));
    }

    // 4. Features
    let comps = cfg.svd_components;
    let feature_settings = FeatureSettings {
        before: nbefore,
        after: nafter,
        components: comps,
        radius_um: cfg.radius_um,
        fit_peaks: cfg.svd_peaks_fit,
        seed: cfg.seed,
    };
    let PeakFeatures { svd, neighbourhoods, data: features } =
        peak_features(client, &mut device, &windows, &positions, &peaks, &feature_settings, |done| {
            stages.report(STAGE_FEATURES, done, n_windows);
        })?;

    // 5. Clustering
    stages.report(STAGE_CLUSTERING, 0, 4);
    let sparse = SparseFeatures { data: &features, components: comps, mask: &neighbourhoods };
    let split = SplitOptions {
        split_radius_um: cfg.split_radius_um,
        recursive: true,
        recursive_depth: cfg.split_depth,
        min_size_split: 2 * cfg.min_cluster_size,
        n_pca_features: cfg.split_pca_features,
        minimum_overlap_ratio: 0.25,
    };
    let start: Vec<i64> = peaks.channels.iter().map(|&c| c as i64).collect();
    let mcs = cfg.min_cluster_size;
    let hdbscan = HdbscanOptions { min_cluster_size: mcs, allow_single_cluster: true };
    let mut clusterer = |x: &[f32], n: usize, d: usize| cluster_hdbscan(client, x, n, d, &hdbscan);
    let labels = split_clusters(&start, &peaks.channels, &sparse, &positions, &split, &mut clusterer);
    stages.report(STAGE_CLUSTERING, 1, 4);
    let clean_opts = CleanOptions {
        sparsify_threshold: Some(cfg.sparsify_threshold),
        min_snr: Some(cfg.min_snr),
        max_jitter: Some(ms(cfg.max_jitter_ms)),
        remove_empty: true,
        mean_sd_ratio_threshold: cfg.mean_sd_ratio_threshold,
    };
    let templates_of = |labels: &[i64]| {
        templates_from_svd(
            labels,
            &peaks.channels,
            &features,
            &neighbourhoods,
            &svd.components,
            comps,
            width,
            channels,
            true,
        )
    };
    // Inside the clustering method: templates, cleaning, merges
    let (t0, max_std) = templates_of(&labels);
    let (cleaned, kept) = clean_templates(&t0, &noise_levels, nbefore, Some(&max_std), &clean_opts);
    let kept_ids: Vec<i64> = kept.iter().map(|&u| t0.unit_ids[u]).collect();
    let labels: Vec<i64> = labels.iter().map(|&l| if l >= 0 && !kept_ids.contains(&l) { -1 } else { l }).collect();
    let merged = merge_by_similarity(&labels, &cleaned, cfg.merge_similarity, cfg.merge_num_shifts, true);
    stages.report(STAGE_CLUSTERING, 2, 4);
    // The sorter: templates and cleaning again, small clusters
    let (t1, max_std) = templates_of(&merged.labels);
    let (cleaned, kept) = clean_templates(&t1, &noise_levels, nbefore, Some(&max_std), &clean_opts);
    let kept_ids: Vec<i64> = kept.iter().map(|&u| t1.unit_ids[u]).collect();
    let labels: Vec<i64> =
        merged.labels.iter().map(|&l| if l >= 0 && !kept_ids.contains(&l) { -1 } else { l }).collect();
    let duration = total as f64 / fs;
    let (_, keep_small) =
        remove_small_clusters(&labels, duration, cfg.min_firing_rate, detected as f64 / selected as f64);
    let final_units: Vec<usize> = (0..cleaned.len()).filter(|&u| keep_small.contains(&cleaned.unit_ids[u])).collect();
    let templates = cleaned.select(&final_units);
    stages.report(STAGE_CLUSTERING, 4, 4);

    // 6. Matching
    let k = templates.len();
    let omp = CircusOmp::new(
        client,
        &templates.data,
        &templates.sparsity,
        k,
        width,
        channels,
        nbefore,
        OmpOptions {
            amplitudes: (cfg.omp_min_amplitude, f32::INFINITY),
            max_failures: cfg.omp_max_failures,
            rank: cfg.omp_rank,
            vicinity: cfg.omp_vicinity,
        },
    );
    let mut spikes = MatchedSpikes::default();
    if k > 0 {
        spikes = match_windows(
            &mut device,
            &windows,
            |w, prepared| omp.scalar_products(client, prepared, w.read_len()),
            |w, products| {
                omp.match_scalar_products(products)
                    .into_iter()
                    .filter(|s| w.valid_local.contains(&s.sample))
                    .map(|s| (w.read_global.start + s.sample as u64, s.template, s.amplitude))
                    .collect()
            },
            |done| stages.report(STAGE_MATCHING, done, n_windows),
        )?;
    }

    // 7. Final cleaning
    let mut templates = templates;
    let mut final_merges = 0;
    if cfg.final_merges && k > 1 {
        stages.report(STAGE_MERGING, 0, 1);
        let opts = AutoMergeOptions {
            max_distance_um: cfg.final_merge_max_distance_um,
            censor_ms: cfg.final_merge_censor_ms,
            sparsity_overlap: cfg.final_merge_sparsity_overlap,
            num_shifts: (cfg.final_merge_max_lag_ms * fs / 1000.0) as usize,
            ..Default::default()
        };
        let merged = merge_units(&spikes, templates, &positions, fs, total, &opts);
        (spikes, templates, final_merges) = (merged.spikes, merged.templates, merged.merges);
        stages.report(STAGE_MERGING, 1, 1);
    }
    let k = templates.len();
    Ok(Spykingcircus2Result {
        sample_rate_hz: fs,
        total_samples: total,
        n_units: k,
        final_merges,
        spike_samples: spikes.samples,
        spike_units: spikes.units,
        spike_scalings: spikes.scalings,
        templates,
        nbefore,
        noise_levels,
        prototype: proto,
        detected,
        selected,
        positions,
        pipeline,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::testing::{accuracies, synthetic};
    use dspk_ops::base::compute::ComputeTarget;

    #[test]
    fn shuffle_is_a_seeded_permutation() {
        let a = shuffled(50, 42);
        let mut sorted = a.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..50).collect::<Vec<_>>());
        assert_eq!(a, shuffled(50, 42));
        assert_ne!(a, shuffled(50, 43));
    }

    /// Recovers well-separated synthetic units.
    #[test]
    fn sorts_synthetic_units() {
        let Ok(target) = ComputeTarget::from_env() else { return };
        let client = target.client().expect("client");
        let (rec, probe) = synthetic();
        let start = std::time::Instant::now();
        let log = |e: &dspk_ops::base::ProgressEvent<'_>| {
            if e.done == e.total {
                eprintln!("  {:>7.2} s {} {}/{}", start.elapsed().as_secs_f64(), e.stage, e.done, e.total);
            }
        };
        let out = run(&client, &rec, &probe, &Spykingcircus2Config::default(), &log).expect("run");
        let acc = accuracies(&rec, &out.spike_samples, &out.spike_units, out.n_units);
        eprintln!(
            "SC2: {} units, {} spikes, detected {}, accuracies {acc:.3?}",
            out.n_units,
            out.spike_samples.len(),
            out.detected
        );
        assert!(acc.iter().filter(|&&a| a >= 0.8).count() >= 5, "{acc:?}");
        assert_eq!(out.to_sorting_output(Some(probe)).units.len() <= out.n_units, true);
    }
}
