//! Tridesclous 2 over a whole recording (`tridesclous2.py` `_run_from_folder`), halo windows through
//! the device as the other runners.
//!
//! 1. **Preprocessing**: Bessel band-pass 150–6000 Hz, common median reference (≥ 32 channels), local
//!    whitening; noise levels (MAD).
//! 2. **Detection**: `locally_exclusive` over every window; a uniform selection of
//!    `max(min_n_peaks, n_peaks_per_channel · channels)` peaks.
//! 3. **Clustering** (`iterative-isosplit`): local SVD features, [`split_clusters`] with
//!    SpikeInterface's isosplit ([`isosplit_si`], clusters under `isosplit_min_cluster_size` → −1),
//!    mean templates from the features, cleaning, merging by similarity, small clusters.
//! 4. **Templates for matching**: each unit's channels within `template_radius_um` of its peaks'
//!    channel barycentre; the mean waveform of its clustered peaks ([`UnitTemplateAccumulator`],
//!    `ms_before` / `ms_after`), zeros off those channels; cleaning.
//! 5. **Matching**: [`TdcPeeler`] per window (host; windows in parallel), with the fine detector.
//! 6. **Final merges** ([`merge_units`], thresholds 0.05 … 0.35, lag `merge_similarity_lag_ms`).

use cubecl::prelude::Client;
use dspk_ops::base::progress::Stages;
use dspk_ops::base::{DspError, DspResult, ProgressSink, RecordingSource};
use dspk_ops::core::buffer;
use dspk_ops::stages::windows::{snippet_fits, spread_windows};
use dspk_ops::stages::{Stage, StageChain};
use dspk_synapse::clustering::{AutoMergeOptions, SparseFeatures, SplitOptions, split_clusters};
use dspk_synapse::detection::{LocallyExclusiveDetector, SpikePolarity};
use dspk_synapse::matching::{FineFilter, TdcPeeler, TdcPeelerOptions, fine_prototype};
use dspk_synapse::probe::{SensorLayout, check_channel_count, positions_xy};
use dspk_synapse::sorter::result::SorterResult;
use dspk_synapse::templates::{
    CleanOptions, Templates, UnitTemplateAccumulator, clean_templates, merge_by_similarity, remove_small_clusters,
    templates_from_svd,
};
use dspk_synapse::types::SortingOutput;

use super::Tridesclous2Config;
use crate::shared::features::{FeatureSettings, PeakFeatures, SelectedPeaks, peak_features};
use crate::shared::final_merge::merge_units;
use crate::shared::isosplit::{IsosplitOptions, isosplit_si};
use crate::shared::preprocessing::{
    self, Chunks, FilterSettings, Preprocessed, PreprocessingSettings, WhiteningSettings,
};
use crate::shared::result::{UnitsView, main_channels};
use crate::shared::window_matching::{MatchedSpikes, match_windows};

/// Sorter name in [`SortingOutput`].
pub const TRIDESCLOUS2_SORTER: &str = "tridesclous2";

pub const STAGE_PREPROCESSING: &str = "Fitting preprocessing";
pub const STAGE_DETECTION: &str = "Detecting spikes";
pub const STAGE_FEATURES: &str = "Computing features";
pub const STAGE_CLUSTERING: &str = "Clustering";
pub const STAGE_TEMPLATES: &str = "Estimating templates";
pub const STAGE_MATCHING: &str = "Matching templates";
pub const STAGE_MERGING: &str = "Merging units";

/// A Tridesclous 2 run.
#[derive(Debug, Clone)]
pub struct Tridesclous2Result {
    pub sample_rate_hz: f64,
    pub total_samples: u64,
    pub n_units: usize,
    pub spike_samples: Vec<u64>,
    pub spike_units: Vec<u32>,
    /// The peeler's amplitude (a scale of the template).
    pub spike_scalings: Vec<f32>,
    pub templates: Templates,
    pub nbefore: usize,
    pub noise_levels: Vec<f64>,
    pub detected: usize,
    pub selected: usize,
    pub final_merges: usize,
    pub positions: Vec<[f32; 2]>,
    pub pipeline: StageChain,
}

impl Tridesclous2Result {
    /// Main channel of each unit: its template's deepest trough.
    pub fn main_channels(&self) -> Vec<usize> {
        main_channels(&self.templates)
    }

    /// The sorter-independent result ([`SorterResult`]).
    pub fn sorter_result(&self) -> SorterResult {
        UnitsView {
            sorter: TRIDESCLOUS2_SORTER,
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

/// The filter chain of `cfg`: Bessel band-pass, common median reference on enough channels.
pub fn filter_stages(cfg: &Tridesclous2Config, channels: usize) -> Vec<Stage> {
    FilterSettings {
        band: cfg.do_bandpass.then_some((cfg.bandpass_low_hz, cfg.bandpass_high_hz)),
        order: cfg.filter_order,
        common_reference_min_channels: cfg.do_common_reference.then_some(cfg.common_reference_min_channels),
    }
    .stages(channels)
}

/// Runs Tridesclous 2 (module docs).
pub fn run(
    client: &Client,
    source: &dyn RecordingSource,
    probe: &SensorLayout,
    cfg: &Tridesclous2Config,
    progress: &dyn ProgressSink,
) -> DspResult<Tridesclous2Result> {
    // Held for the whole run, on this thread
    let _pinned = cfg.reproducible.then(dspk_ops::base::compute::pin_tuned_choices);
    let info = source.info();
    let (channels, total, fs) = (info.channel_count(), info.samples, info.sample_rate_hz());
    check_channel_count(probe, channels)?;
    let positions = positions_xy(probe);
    let ms = |v: f64| (v * fs / 1000.0) as usize;
    let (cb, ca) = (ms(cfg.clustering_ms_before), ms(cfg.clustering_ms_after));
    let (nbefore, nafter) = (ms(cfg.ms_before), ms(cfg.ms_after));
    let width = nbefore + nafter;
    if total < (4 * width) as u64 {
        return Err(DspError::InvalidConfig(format!("{total} samples: too short for {width}-sample waveforms")));
    }
    let names = [
        (STAGE_PREPROCESSING, "chunks"),
        (STAGE_DETECTION, "windows"),
        (STAGE_FEATURES, "windows"),
        (STAGE_CLUSTERING, "steps"),
        (STAGE_TEMPLATES, "windows"),
        (STAGE_MATCHING, "windows"),
        (STAGE_MERGING, "steps"),
    ];
    let stages = Stages::new(progress, &names);

    // 1. Preprocessing
    let settings = PreprocessingSettings {
        filters: filter_stages(cfg, channels),
        whitening: cfg.do_whiten.then(|| WhiteningSettings {
            radius_um: cfg.whitening_radius_um,
            epsilon: cfg.whitening_epsilon,
            chunks: Chunks { count: cfg.whitening_chunks, samples: ms(cfg.whitening_chunk_ms) as u64 },
        }),
        noise: Chunks { count: cfg.noise_chunks, samples: ms(cfg.noise_chunk_ms) as u64 },
        window: ((cfg.chunk_sec * fs) as u64).max(1),
        // Peeler: 2 · max(nbefore, nafter) and the fine detector's sweep + prototype; detection sweeps
        margin: (4 * width + ms(cfg.detection_exclude_sweep_ms) + 2) as u64,
    };
    let Preprocessed { mut device, pipeline, noise_levels, windows, halos } =
        preprocessing::fit(client, source, &positions, settings, |done, n| {
            stages.report(STAGE_PREPROCESSING, done, n);
        })?;
    let n_windows = windows.len() as u64;

    // 2. Detection over the whole recording, uniform selection
    let detector = LocallyExclusiveDetector::new(
        client,
        &positions,
        &noise_levels,
        cfg.detect_threshold,
        cfg.detection_radius_um,
        ms(cfg.detection_exclude_sweep_ms),
        SpikePolarity::Negative,
    );
    let mut peaks = Vec::new();
    let mut done = 0u64;
    device.for_each_while(&windows, |w, prepared| {
        peaks.extend(detector.detect(client, prepared, w.read_len(), w.valid_local.clone(), w.read_global.start));
        done += 1;
        stages.report(STAGE_DETECTION, done, n_windows);
        Ok(true)
    })?;
    let detected = peaks.len();
    if detected == 0 {
        return Err(DspError::InvalidConfig("no peak reached the detection threshold".into()));
    }
    let all_samples: Vec<u64> = peaks.iter().map(|p| p.sample_index).collect();
    let all_channels: Vec<usize> = peaks.iter().map(|p| p.channel_id).collect();
    let n_peaks = cfg.min_n_peaks.max(cfg.n_peaks_per_channel * channels);
    let peaks = SelectedPeaks::uniform(&all_samples, &all_channels, n_peaks, cfg.seed);
    let selected = peaks.len();

    // 3. Clustering: SVD features, splits, templates, cleaning, merges, small clusters
    let comps = cfg.n_svd_components_per_channel;
    let feature_settings = FeatureSettings {
        before: cb,
        after: ca,
        components: comps,
        radius_um: cfg.features_radius_um,
        fit_peaks: cfg.svd_peaks_fit,
        seed: cfg.seed,
    };
    let PeakFeatures { svd, neighbourhoods, data: features } =
        peak_features(client, &mut device, &windows, &positions, &peaks, &feature_settings, |done| {
            stages.report(STAGE_FEATURES, done, n_windows);
        })?;
    stages.report(STAGE_CLUSTERING, 0, 3);
    let sparse = SparseFeatures { data: &features, components: comps, mask: &neighbourhoods };
    let split = SplitOptions {
        split_radius_um: cfg.split_radius_um,
        recursive: true,
        recursive_depth: cfg.clustering_recursive_depth,
        min_size_split: cfg.min_size_split,
        n_pca_features: cfg.n_pca_features,
        minimum_overlap_ratio: 0.25,
    };
    let iso = IsosplitOptions {
        isocut_threshold: cfg.isocut_threshold,
        min_cluster_size: cfg.isosplit_min_cluster_size,
        max_iterations_per_pass: cfg.isosplit_max_iterations_per_pass,
        ..Default::default()
    };
    let (n_init, mcs, seed) = (cfg.isosplit_n_init, cfg.isosplit_min_cluster_size.max(1), cfg.seed);
    let mut clusterer = |x: &[f32], n: usize, d: usize| -> Vec<i32> {
        // LocalFeatureClustering's isosplit branch: n_init lowered for small sets, small clusters → −1
        let n_init = if n_init > n / mcs { (n / (2 * mcs)).max(2) } else { n_init };
        let x64: Vec<f64> = x.iter().map(|&v| v as f64).collect();
        let labels = isosplit_si(&x64, n, d, n_init, seed, &iso);
        let mut counts = std::collections::HashMap::new();
        labels.iter().for_each(|&l| *counts.entry(l).or_insert(0usize) += 1);
        labels.iter().map(|l| if counts[l] < mcs { -1 } else { *l as i32 }).collect()
    };
    let start: Vec<i64> = peaks.channels.iter().map(|&c| c as i64).collect();
    let labels = split_clusters(&start, &peaks.channels, &sparse, &positions, &split, &mut clusterer);
    stages.report(STAGE_CLUSTERING, 1, 3);
    let clean_opts = CleanOptions {
        sparsify_threshold: Some(cfg.clustering_sparsify_threshold),
        min_snr: Some(cfg.clustering_min_snr),
        max_jitter: Some(ms(cfg.template_max_jitter_ms)),
        remove_empty: true,
        mean_sd_ratio_threshold: f64::INFINITY,
    };
    let (t0, _) = templates_from_svd(
        &labels,
        &peaks.channels,
        &features,
        &neighbourhoods,
        &svd.components,
        comps,
        cb + ca,
        channels,
        false,
    );
    let (cleaned, kept) = clean_templates(&t0, &noise_levels, cb, None, &clean_opts);
    let kept_ids: Vec<i64> = kept.iter().map(|&u| t0.unit_ids[u]).collect();
    let labels: Vec<i64> = labels.iter().map(|&l| if l >= 0 && !kept_ids.contains(&l) { -1 } else { l }).collect();
    let merged = merge_by_similarity(&labels, &cleaned, cfg.merge_similarity, ms(cfg.merge_similarity_lag_ms), true);
    let duration = total as f64 / fs;
    let (labels, keep_small) =
        remove_small_clusters(&merged.labels, duration, cfg.min_firing_rate, detected as f64 / selected as f64);
    let unit_ids: Vec<i64> = merged.templates.unit_ids.iter().copied().filter(|id| keep_small.contains(id)).collect();
    stages.report(STAGE_CLUSTERING, 3, 3);

    // 4. Templates for matching: channels around each unit's peaks' barycentre, mean waveforms
    let k0 = unit_ids.len();
    let index_of = |l: i64| unit_ids.iter().position(|&u| u == l);
    let unit_of: Vec<i32> =
        labels.iter().map(|&l| if l >= 0 { index_of(l).map_or(-1, |u| u as i32) } else { -1 }).collect();
    let mut sparsity = vec![false; k0 * channels];
    for u in 0..k0 {
        let mut counts: std::collections::BTreeMap<u32, f64> = std::collections::BTreeMap::new();
        for (i, &uu) in unit_of.iter().enumerate() {
            if uu == u as i32 {
                *counts.entry(peaks.channels[i]).or_default() += 1.0;
            }
        }
        let total_w: f64 = counts.values().sum();
        let (mut bx, mut by) = (0.0f64, 0.0f64);
        for (&c, &n) in &counts {
            bx += positions[c as usize][0] as f64 * n / total_w;
            by += positions[c as usize][1] as f64 * n / total_w;
        }
        for c in 0..channels {
            sparsity[u * channels + c] =
                ((positions[c][0] as f64 - bx).hypot(positions[c][1] as f64 - by)) <= cfg.template_radius_um as f64;
        }
    }
    let mut acc = UnitTemplateAccumulator::new(client, k0.max(1), channels, nbefore, width);
    let mut done = 0u64;
    device.for_each_while(&windows, |w, prepared| {
        let (s, l): (Vec<u32>, Vec<i32>) = peaks
            .in_window(w)
            .map(|i| ((peaks.samples[i] - w.read_global.start) as u32, unit_of[i]))
            .filter(|&(s, l)| l >= 0 && snippet_fits(s as usize, nbefore, nafter, w.read_len()))
            .unzip();
        acc.add(prepared, w.read_len(), &s, &l);
        done += 1;
        stages.report(STAGE_TEMPLATES, done, n_windows);
        Ok(true)
    })?;
    let mean = buffer::download_prefix::<f32>(client, acc.device_mean().clone(), k0.max(1) * channels * width);
    let mut data = vec![0.0f32; k0 * width * channels];
    for u in 0..k0 {
        for c in 0..channels {
            if sparsity[u * channels + c] {
                for s in 0..width {
                    data[(u * width + s) * channels + c] = mean[(u * channels + c) * width + s];
                }
            }
        }
    }
    let t1 = Templates { unit_ids: unit_ids.clone(), width, channels, data, sparsity };
    let peel_clean = CleanOptions {
        sparsify_threshold: Some(cfg.template_sparsify_threshold),
        min_snr: Some(cfg.template_min_snr_ptp),
        max_jitter: Some(ms(cfg.template_max_jitter_ms)),
        remove_empty: true,
        mean_sd_ratio_threshold: f64::INFINITY,
    };
    let (templates, _) = clean_templates(&t1, &noise_levels, nbefore, None, &peel_clean);
    let k = templates.len();

    // 5. Matching
    let opts = TdcPeelerOptions {
        exclude_sweep_ms: cfg.peeler_exclude_sweep_ms,
        detect_threshold: cfg.detect_threshold,
        detection_radius_um: cfg.peeler_detection_radius_um,
        cluster_radius_um: cfg.peeler_cluster_radius_um,
        amplitude_fitting_radius_um: cfg.peeler_amplitude_fitting_radius_um,
        sample_shift: cfg.peeler_sample_shift,
        ms_before: cfg.peeler_ms_before,
        ms_after: cfg.peeler_ms_after,
        max_peeler_loop: cfg.peeler_max_loop,
        amplitude_limits: (cfg.peeler_amplitude_min, cfg.peeler_amplitude_max),
        use_fine_detector: cfg.peeler_fine_detector,
    };
    let fine = match (cfg.peeler_fine_detector, fine_prototype(&templates, nbefore)) {
        (true, Some(proto)) => {
            let mut chunks = Vec::new();
            device.for_each_while(
                &spread_windows(total, cfg.fine_detector_chunks, ms(500.0) as u64, halos),
                |w, prepared| {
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
                    chunks.push((buffer::download_prefix::<f32>(client, part, channels * v), v));
                    Ok(true)
                },
            )?;
            Some(FineFilter::fit(&proto, nbefore, &positions, &chunks, cfg.detect_threshold))
        }
        _ => None,
    };
    let peeler = TdcPeeler::new(templates.clone(), nbefore, &positions, &noise_levels, fs, fine, opts);
    let mut spikes = MatchedSpikes::default();
    if k > 0 {
        spikes = match_windows(
            &mut device,
            &windows,
            |w, prepared| buffer::download_prefix::<f32>(client, prepared.clone(), channels * w.read_len()),
            |w, mut x| {
                peeler
                    .peel(&mut x, w.read_len())
                    .into_iter()
                    .filter(|s| s.sample >= 0 && w.valid_local.contains(&(s.sample as usize)))
                    .map(|s| (w.read_global.start + s.sample as u64, s.unit as u32, s.amplitude as f32))
                    .collect()
            },
            |done| stages.report(STAGE_MATCHING, done, n_windows),
        )?;
    }

    // 6. Final merges
    let mut templates = templates;
    let mut final_merges = 0;
    if cfg.final_merges && k > 1 {
        stages.report(STAGE_MERGING, 0, 1);
        let opts = AutoMergeOptions {
            template_diff_thresholds: (1..8).map(|i| 0.05 * i as f64).collect(),
            max_distance_um: cfg.final_merge_max_distance_um,
            censor_ms: cfg.final_merge_censor_ms,
            sparsity_overlap: cfg.final_merge_sparsity_overlap,
            num_shifts: ms(cfg.merge_similarity_lag_ms),
            ..Default::default()
        };
        let merged = merge_units(&spikes, templates, &positions, fs, total, &opts);
        (spikes, templates, final_merges) = (merged.spikes, merged.templates, merged.merges);
        stages.report(STAGE_MERGING, 1, 1);
    }
    Ok(Tridesclous2Result {
        sample_rate_hz: fs,
        total_samples: total,
        n_units: templates.len(),
        spike_samples: spikes.samples,
        spike_units: spikes.units,
        spike_scalings: spikes.scalings,
        templates,
        nbefore,
        noise_levels,
        detected,
        selected,
        final_merges,
        positions,
        pipeline,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::testing::{accuracies, synthetic};
    use dspk_ops::base::compute::ComputeTarget;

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
        let out = run(&client, &rec, &probe, &Tridesclous2Config::default(), &log).expect("run");
        let acc = accuracies(&rec, &out.spike_samples, &out.spike_units, out.n_units);
        eprintln!(
            "TDC2: {} units, {} spikes, detected {}, merges {}, accuracies {acc:.3?}",
            out.n_units,
            out.spike_samples.len(),
            out.detected,
            out.final_merges
        );
        assert!(acc.iter().filter(|&&a| a >= 0.8).count() >= 5, "{acc:?}");
    }
}
