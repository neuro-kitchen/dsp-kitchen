//! Kilosort4-family runner (Kilosort4, and EMUsort through [`RunPlan::emusort`]): out-of-core
//! halo-window streaming over a recording, every window processed on the device.
//!
//! Its passes, as upstream (Kilosort4 v4.0.18 / EMUsort `a06bb60`; drift correction as Kilosort4 v4.1):
//! 1. **Fit** (every `nskip`-th window, the last window excluded): high-pass Butterworth + optional
//!    common average reference; on the device, the whitening second moment (`X Xᵀ / n` per window,
//!    equal weight) and, for EMUsort, the channel-delay cross-correlation. Each downloads once, at
//!    the end. Local k-NN whitening completes the preprocessing
//!    [`StageChain`](dspk_ops::stages::StageChain).
//! 2. **Universal templates** (every `nskip`-th window, the last included; more windows if too few
//!    clips): preprocessing and delay removal on the device, clips on the host, then `wPCA` /
//!    `wTEMP`. Or predefined templates ([`RunPlan::templates`], the hub).
//! 3. **Drift** (Kilosort4, `nblocks ≥ 1`): universal-template detection over every window, the
//!    spikes' depths and amplitudes give each batch's shift (`crate::drift`); the later passes are
//!    corrected on the device after whitening.
//! 4. **Detection** over every window: preprocessing, delay removal, drift correction and
//!    universal-template detection on the device; only spikes come back.
//! 5. **Clustering** of the detections, and the learned templates of their units.
//! 6. **Matching** of the learned templates over every window, and the matches' clustering.
//! 7. **Merges** of units alike and mutually refractory, then the removal of duplicate spikes.
//!
//! Spike samples are in the delay-aligned frame (the reference channel's time), as upstream.

mod fit;
mod learn;
mod plan;
mod result;
#[cfg(test)]
mod tests;

use cubecl::prelude::Client;
use cubecl::server::Handle;
use dspk_ops::base::progress::Stages;
use dspk_ops::base::{ChunkSchedule, DspError, DspResult, ProgressSink, RecordingSource};
use dspk_ops::stages::ChainWorkspace;
use dspk_ops::stages::windows::{DeviceWindows, WindowAligner};
use dspk_synapse::probe::{SensorLayout, positions_xy};

use super::Kilosort4Config;
use super::clustering::{SpikeClusters, cluster_spikes};
use super::detect::{TemplateCentres, UniversalDetector, UniversalSpike};
use super::learned::learned_templates;
use super::matching::TemplateMatcher;
use crate::clustering::merges::global_merges;
use crate::delays::ChannelAligner;
use crate::drift::{DriftCorrector, DriftModel, DriftSpike, estimate_drift};

use fit::fit_with_stages;
pub use fit::{BANDPASS_ORDER, WHITENING_EPSILON, filter_stages, fit_preprocessing};
use learn::{learn_from_windows, predefined_templates};
pub use plan::{ChannelDelays, FitSettings, FittedPreprocessing, KILOSORT4_SORTER, RunPlan};
pub use result::Kilosort4Result;

/// Progress stages of a run (reported in this order; a run reports only the ones it has), and
/// what each counts.
pub const STAGE_FIT: &str = "Fitting preprocessing";
pub const STAGE_CLIPS: &str = "Finding clips";
pub const STAGE_TEMPLATES: &str = "Learning templates";
pub const STAGE_DRIFT: &str = "Computing drift";
pub const STAGE_DETECTION: &str = "Detecting spikes";
pub const STAGE_CLUSTERING: &str = "Clustering spikes";
pub const STAGE_MATCHING: &str = "Matching templates";
pub const STAGE_RECLUSTERING: &str = "Clustering matched spikes";
pub const STAGE_MERGES: &str = "Merging units";
const SECTIONS: &str = "sections";
const WINDOWS: &str = "windows";
const STEPS: &str = "steps";
const UNITS: &str = "units";

/// The stages `plan` has, in order, and what each counts.
fn stage_names(plan: &RunPlan) -> Vec<(&'static str, &'static str)> {
    let ks = &plan.config;
    let mut names = Vec::new();
    if plan.fitted.is_none() {
        names.push((STAGE_FIT, WINDOWS));
    }
    if ks.templates_from_data {
        names.extend([(STAGE_CLIPS, WINDOWS), (STAGE_TEMPLATES, STEPS)]);
    }
    if ks.drift.enabled() {
        names.push((STAGE_DRIFT, WINDOWS));
    }
    names.extend([
        (STAGE_DETECTION, WINDOWS),
        (STAGE_CLUSTERING, SECTIONS),
        (STAGE_MATCHING, WINDOWS),
        (STAGE_RECLUSTERING, SECTIONS),
    ]);
    if ks.global_merge.enabled {
        names.push((STAGE_MERGES, UNITS));
    }
    names
}

/// Runs `plan` over `source` on `client`'s device, reporting the stages it has ([`STAGE_FIT`] to
/// [`STAGE_MERGES`]) to `progress`.
pub fn run_plan(
    client: &Client,
    source: &dyn RecordingSource,
    probe: &SensorLayout,
    plan: &RunPlan,
    progress: &dyn ProgressSink,
) -> DspResult<Kilosort4Result> {
    let info = source.info();
    let (channels, total, fs) = (info.channel_count(), info.samples, info.sample_rate_hz());
    let plan = &plan.resolved(fs);
    let ks = &plan.config;
    // Held for the whole run (fit, learning, detection), on this thread
    let _pinned = ks.reproducible.then(dspk_ops::base::compute::pin_tuned_choices);
    let names = stage_names(plan);
    let stages = Stages::new(progress, &names);
    let fitted = match &plan.fitted {
        Some(fitted) if fitted.settings == FitSettings::of(plan, info) => fitted.clone(),
        Some(fitted) => {
            return Err(DspError::InvalidConfig(format!(
                "the given preprocessing was fitted with {:?}, this run needs {:?}",
                fitted.settings,
                FitSettings::of(plan, info)
            )));
        }
        None => fit_with_stages(client, source, probe, plan, &stages)?,
    };
    let schedule = &fitted.schedule;
    let max_window = schedule.max_read_samples();
    let workspace = ChainWorkspace::<f32>::new(client.clone(), fitted.pipeline.clone(), channels, max_window, fs)?;
    let aligner = fitted.channel_delays.as_ref().map(|d| ChannelAligner::new(client, d.delays.clone(), max_window));
    // Preprocessed (and delay-aligned) windows, on the device
    let mut device = DeviceWindows::new(source, workspace, aligner.map(|a| Box::new(a) as Box<dyn WindowAligner>));
    // Artifact windows zeroed (after the delays, before the drift correction)
    if let Some(threshold) = ks.artifact_threshold {
        device.push_aligner(Box::new(crate::artifacts::ArtifactBlanker::new(client, channels, max_window, threshold)));
    }

    // 2. Universal templates
    let mut templates = if ks.templates_from_data {
        learn_from_windows(client, &mut device, schedule, channels, plan, &stages, true)?
    } else {
        predefined_templates(plan)?
    };
    if templates.nt != ks.nt {
        return Err(DspError::InvalidConfig(format!(
            "universal templates have nt = {}, the config nt = {}",
            templates.nt, ks.nt
        )));
    }

    let centres = TemplateCentres::new(probe, &ks.centres)?;
    let mut detector =
        UniversalDetector::new(client, channels, max_window, &centres, &templates, ks.th_universal, ks.nt0min())?;

    // 2b. Drift: universal-template spikes of every window, their depths and amplitudes, give each
    //     batch's shift (on the host: the spikes come back anyway); later passes are corrected on
    //     the device (`crate::drift`). Upstream detects twice as well.
    let drift = if ks.drift.enabled() {
        let model = correct_drift(client, &mut device, &mut detector, schedule, probe, ks, &stages)?;
        // As upstream's second detection: the universal templates learned again, from the
        // drift-corrected windows
        if ks.templates_from_data {
            templates = learn_from_windows(client, &mut device, schedule, channels, plan, &stages, false)?;
            detector = UniversalDetector::new(
                client,
                channels,
                max_window,
                &centres,
                &templates,
                ks.th_universal,
                ks.nt0min(),
            )?;
        }
        Some(model)
    } else {
        None
    };

    // 3. Detection: only spikes leave the device
    let spikes = window_spikes(&mut device, schedule, &stages, STAGE_DETECTION, |prepared, samples| {
        detector.detect(prepared, samples)
    })?;

    // 4. Clustering into units (features on the host since detection; each section goes up once)
    let mut seeded = ks.clustering;
    seeded.graph.seed = plan.learn.seed;
    // The first clustering uses bimodality only (paper); the clustering of the matched spikes also
    // keeps halves with a refractory cross-correlogram together
    let clusters = cluster_spikes(
        client,
        &spikes,
        &centres,
        probe,
        channels,
        templates.n_pcs,
        &seeded,
        None,
        &mut |done, total| stages.report(STAGE_CLUSTERING, done, total),
    );
    // 5. Learned templates (aligned, near-duplicates merged)
    let learned = learned_templates(client, &clusters, &templates, &ks.template_merge);
    drop(detector);

    // 6. Learned-template matching over every window (matching pursuit), then the matched spikes'
    //    clustering. Without learned templates the detections stand.
    let (spikes, clusters, detected_spikes, first_clusters) = if learned.n == 0 {
        (spikes.clone(), clusters.clone(), spikes, clusters)
    } else {
        let mut matcher = TemplateMatcher::new(
            client,
            &learned,
            &templates,
            &centres,
            max_window,
            ks.th_learned,
            ks.nt0min(),
            ks.max_peels,
        )?;
        let matched = window_spikes(&mut device, schedule, &stages, STAGE_MATCHING, |prepared, samples| {
            matcher.match_window(prepared, samples, 0..samples)
        })?;
        drop(matcher);
        let reclustered = cluster_spikes(
            client,
            &matched,
            &centres,
            probe,
            channels,
            templates.n_pcs,
            &seeded,
            Some(fs),
            &mut |d, total| stages.report(STAGE_RECLUSTERING, d, total),
        );
        (matched, reclustered, spikes, clusters)
    };

    // 7. Global merges: units whose waveforms are alike and whose spikes are mutually refractory
    let (clusters, merges) = if ks.global_merge.enabled {
        stages.report(STAGE_MERGES, 0, clusters.n_units as u64);
        let samples: Vec<u64> = spikes.iter().map(|s| s.sample as u64).collect();
        let merged = global_merges(client, &clusters, &samples, &templates, fs, &ks.global_merge);
        stages.report(STAGE_MERGES, clusters.n_units as u64, clusters.n_units as u64);
        (merged.clusters, merged.merges)
    } else {
        (clusters, 0)
    };

    // 8. Duplicates: a unit's spikes closer than `duplicate_spike_ms` to its previous kept spike
    let window = (ks.duplicate_spike_ms * fs / 1000.0).round() as u64;
    let (spikes, clusters, duplicates) = drop_duplicates(spikes, clusters, window);

    Ok(Kilosort4Result {
        sorter: plan.sorter,
        merges,
        duplicates,
        label_refractory: ks.clustering.refractory,
        fitted,
        templates,
        spikes,
        clusters,
        detected: detected_spikes,
        first_clusters,
        learned,
        drift,
        centre_channels: (0..centres.n_centres()).map(|k| centres.ic[k] as usize).collect(),
        centre_positions: centres.positions,
        sample_rate_hz: fs,
        total_samples: total,
        reproducible: ks.reproducible,
        device: dspk_ops::base::compute::tune::tune_id(client),
    })
}

/// The drift of the recording from the universal-template spikes of every window (depth and
/// amplitude), its correction added to the windows `device` gives from now on.
fn correct_drift(
    client: &Client,
    device: &mut DeviceWindows<'_>,
    detector: &mut UniversalDetector,
    schedule: &ChunkSchedule,
    probe: &SensorLayout,
    ks: &Kilosort4Config,
    stages: &Stages<'_>,
) -> DspResult<DriftModel> {
    let windows = schedule.len() as u64;
    let mut drift_spikes = Vec::new();
    let mut seen = 0u64;
    stages.report(STAGE_DRIFT, 0, windows);
    device.for_each_while(schedule.windows(), |window, prepared| {
        for spike in detector.detect_for_drift(prepared, window.read_len())? {
            if window.remap_event(spike.sample).is_some() {
                drift_spikes.push(DriftSpike { batch: window.index, y_um: spike.y_um, amplitude: spike.amplitude });
            }
        }
        seen += 1;
        stages.report(STAGE_DRIFT, seen, windows);
        Ok(true)
    })?;
    let positions = positions_xy(probe);
    let channel_y: Vec<f32> = positions.iter().map(|p| p[1]).collect();
    let model = estimate_drift(&drift_spikes, schedule.len(), &channel_y, ks.th_universal, &ks.drift);
    device.push_aligner(Box::new(DriftCorrector::new(
        client,
        model.clone(),
        &positions,
        ks.drift.sig_interp_um,
        schedule.max_read_samples(),
    )));
    Ok(model)
}

/// The spikes `find` gives for every window (its samples: the window's), those the window owns,
/// at their recording samples; progress as `stage`.
fn window_spikes(
    device: &mut DeviceWindows<'_>,
    schedule: &ChunkSchedule,
    stages: &Stages<'_>,
    stage: &str,
    mut find: impl FnMut(&Handle, usize) -> DspResult<Vec<UniversalSpike>>,
) -> DspResult<Vec<UniversalSpike>> {
    let windows = schedule.len() as u64;
    let mut spikes = Vec::new();
    let mut done = 0u64;
    stages.report(stage, 0, windows);
    device.for_each_while(schedule.windows(), |window, prepared| {
        for mut spike in find(prepared, window.read_len())? {
            if let Some(global) = window.remap_event(spike.sample) {
                spike.sample = global as usize;
                spikes.push(spike);
            }
        }
        done += 1;
        stages.report(stage, done, windows);
        Ok(true)
    })?;
    Ok(spikes)
}

/// `spikes` and their labels without the duplicates ([`duplicate_mask`]), and how many were removed.
fn drop_duplicates(
    spikes: Vec<UniversalSpike>,
    clusters: SpikeClusters,
    window: u64,
) -> (Vec<UniversalSpike>, SpikeClusters, usize) {
    let keep = duplicate_mask(&spikes, &clusters.labels, window);
    let duplicates = keep.iter().filter(|&&k| !k).count();
    if duplicates == 0 {
        return (spikes, clusters, 0);
    }
    let labels = clusters.labels.iter().zip(&keep).filter(|(_, k)| **k).map(|(&l, _)| l).collect();
    let spikes = spikes.into_iter().zip(&keep).filter(|(_, k)| **k).map(|(s, _)| s).collect();
    (spikes, SpikeClusters { labels, ..clusters }, duplicates)
}

/// Which spikes to keep: per unit, in time order, a spike within `window` samples of the unit's
/// previous kept spike is a duplicate (matching pursuit re-matching a template's own residual).
/// `window = 0` keeps everything.
fn duplicate_mask(spikes: &[UniversalSpike], labels: &[u32], window: u64) -> Vec<bool> {
    let mut keep = vec![true; spikes.len()];
    if window == 0 {
        return keep;
    }
    let mut order: Vec<usize> = (0..spikes.len()).collect();
    order.sort_by_key(|&i| (labels[i], spikes[i].sample, i));
    let mut last: Option<(u32, u64)> = None;
    for i in order {
        let (u, t) = (labels[i], spikes[i].sample as u64);
        match last {
            Some((lu, lt)) if lu == u && t - lt <= window => keep[i] = false,
            _ => last = Some((u, t)),
        }
    }
    keep
}
