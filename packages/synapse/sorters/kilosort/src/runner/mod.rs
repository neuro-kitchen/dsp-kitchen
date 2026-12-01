//! Kilosort4-family runner (Kilosort4, and EMUsort through [`RunPlan::emusort`]): out-of-core
//! halo-window streaming over a recording, every window processed on the device.
//!
//! Its passes, as upstream (Kilosort4 v4.0.18 / EMUsort `a06bb60`; drift correction as Kilosort4 v4.1):
//! 1. **Fit** (every `nskip`-th window, the last window excluded): high-pass Butterworth + optional
//!    common average reference; on the device, the whitening second moment (`X Xᵀ / n` per window,
//!    equal weight) and, for EMUsort, the channel-delay cross-correlation. Each downloads once, at
//!    the end. Local k-NN whitening completes the preprocessing [`Pipeline`].
//! 2. **Universal templates** (every `nskip`-th window, the last included; more windows if too few
//!    clips): preprocessing and delay removal on the device, clips on the host, then `wPCA` /
//!    `wTEMP`. Or predefined templates ([`RunPlan::templates`], the hub).
//! 3. **Drift** (Kilosort4, `nblocks ≥ 1`): universal-template detection over every window, the
//!    spikes' depths and amplitudes give each batch's shift (`crate::drift`); the later passes are
//!    corrected on the device after whitening.
//! 4. **Detection** over every window: preprocessing, delay removal, drift correction and
//!    universal-template detection on the device; only spikes come back.
//!
//! Spike samples are in the delay-aligned frame (the reference channel's time), as upstream.

use cubecl::prelude::Client;
use cubecl::server::Handle;
use dspk_ops::base::progress::Stages;
use dspk_ops::base::{ChunkSchedule, DspError, DspResult, HaloWindow, ProgressSink, RecordingSource};
use dspk_ops::core::buffer;
use dspk_ops::filter::{FilterBand, FilterSpec};
use dspk_ops::linalg::SecondMomentAccumulator;
use dspk_ops::pipeline::{Pipeline, PipelineStage, PipelineWorkspace};
use dspk_ops::spatial::SpatialWhitening;
use dspk_synapse::core::{SortingOutput, WaveformTemplate};
use dspk_synapse::io::probe::SensorLayout;

use dspk_synapse::metrics::{CompositeScoreOptions, RefractoryOptions};
use dspk_synapse::sorter::result::{AmplitudeScale, SorterResult};
use dspk_synapse::sorter::windows::{DeviceWindows, WindowAligner};

use super::Kilosort4Config;
use super::clustering::{SpikeClusters, cluster_spikes};
use super::detect::{TemplateCentres, UniversalDetector, UniversalSpike};
use super::learned::{LearnedTemplates, learned_templates};
use super::matching::TemplateMatcher;
use super::templates::{
    LearnOptions, MAX_CLIPS, UniversalTemplates, extract_clips, learn_universal_templates_with_progress,
};
use crate::clustering::merges::global_merges;
use crate::delays::{ChannelAligner, ChannelDelayEstimator};

/// Butterworth order of the band-pass (per edge): Kilosort4's high-pass order.
pub const BANDPASS_ORDER: usize = 3;

/// Regularization added to covariance eigenvalues before local whitening. Checked 2026-10-08
/// against Kilosort4's saved `whitening_mat_dat.npy` (test Neuropixels file): the covariance
/// eigenvalues it implies are 11–277 (int16 units²), so ε changes them by < 10⁻⁷ and any ε ≤ 10⁻³
/// whitens the same.
pub const WHITENING_EPSILON: f32 = 1e-6;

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

/// Sorter name of a Kilosort4 run in [`SortingOutput`].
pub const KILOSORT4_SORTER: &str = "kilosort4";

fn filter_error(e: dspk_ops::filter::OpsError) -> DspError {
    DspError::InvalidConfig(e.to_string())
}

/// Every `nskip`-th window, as upstream (`range(0, n_batches, nskip)`): a recording of `nskip`
/// windows or fewer is learned from window 0 alone (clip collection scans further only if that
/// gives too few clips to learn from).
fn learning_stride(nskip: usize) -> usize {
    nskip.max(1)
}

/// What a run does: Kilosort4's settings plus the variant's additions.
#[derive(Debug, Clone)]
pub struct RunPlan {
    /// Sorter name in [`SortingOutput`].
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
    pub pipeline: Pipeline,
    pub whitening: SpatialWhitening,
    pub channel_delays: Option<ChannelDelays>,
    pub schedule: ChunkSchedule,
    pub halos: (u64, u64),
}

/// Results of a Kilosort4-family run.
#[derive(Debug, Clone)]
pub struct Kilosort4Result {
    pub sorter: &'static str,
    /// Pass 1: preprocessing pipeline, whitening, channel delays, schedule and halos (reusable
    /// through [`RunPlan::fitted`]).
    pub fitted: FittedPreprocessing,
    pub templates: UniversalTemplates,
    pub spikes: Vec<UniversalSpike>,
    /// Units of the spikes (`clusters.labels[i]` is the unit of `spikes[i]`).
    pub clusters: SpikeClusters,
    /// The universal-template detections and their first clustering (from which the learned
    /// templates come); `spikes` are the learned-template matches.
    pub detected: Vec<UniversalSpike>,
    pub first_clusters: SpikeClusters,
    /// The units' templates aligned and merged: what learned-template matching would use.
    pub learned: LearnedTemplates,
    /// Global merges applied to the final units ([`Kilosort4Config::global_merge`]).
    pub merges: usize,
    /// Spikes removed as duplicates ([`Kilosort4Config::duplicate_spike_ms`]).
    pub duplicates: usize,
    /// The auto-correlogram test that labels units *good* (refractory) or *mua*.
    pub label_refractory: RefractoryOptions,
    /// The drift the run corrected ([`Kilosort4Config::drift`]); `None` when it was off.
    pub drift: Option<crate::drift::DriftModel>,
    /// `(x, y)` µm of every template centre (`UniversalSpike::centre` indexes it).
    pub centre_positions: Vec<[f32; 2]>,
    /// Recording channel nearest to every template centre.
    pub centre_channels: Vec<usize>,
    pub sample_rate_hz: f64,
    pub total_samples: u64,
    /// Whether the run pinned its result-changing tuned choices ([`Kilosort4Config::reproducible`]).
    pub reproducible: bool,
    /// The device the run used (runtime and the properties that shape its launches): reproducible
    /// runs give the same spikes on the same device.
    pub device: String,
}

impl Kilosort4Result {
    /// The run as a [`SorterResult`]: one unit per cluster ([`Kilosort4Result::clusters`]); spike
    /// locations are the response-weighted centre of mass `(x, y)` (µm); a unit's template is its
    /// mean PC features projected back through `wPCA` (`[channels, nt]`, whitened units) on the
    /// channels its spikes cover. Amplitudes are whitened σ ([`AmplitudeScale::Whitened`]).
    pub fn sorter_result(&self) -> SorterResult {
        let (clusters, n_centres) = (&self.clusters, self.centre_positions.len());
        let (nt, n_pcs, channels, n_units) = (self.templates.nt, clusters.n_pcs, clusters.channels, clusters.n_units);
        let kept: Vec<(&UniversalSpike, u32)> = self
            .spikes
            .iter()
            .zip(clusters.labels.iter().copied())
            .filter(|(s, u)| s.centre < n_centres && (*u as usize) < n_units)
            .collect();
        let mut counts = vec![0usize; n_units];
        kept.iter().for_each(|(_, u)| counts[*u as usize] += 1);
        SorterResult {
            sorter: self.sorter.to_string(),
            sample_rate_hz: self.sample_rate_hz,
            total_samples: self.total_samples,
            n_units,
            spike_samples: kept.iter().map(|(s, _)| s.sample as u64).collect(),
            spike_units: kept.iter().map(|(_, u)| *u).collect(),
            spike_amplitudes: kept.iter().map(|(s, _)| s.amplitude).collect(),
            spike_locations: kept.iter().map(|(s, _)| [s.x_um, s.y_um, 0.0]).collect(),
            templates: (0..n_units).map(|u| self.unit_waveform(u, nt, n_pcs, channels, counts[u])).collect(),
            amplitude_scale: AmplitudeScale::Whitened,
            label_refractory: self.label_refractory,
            composite: CompositeScoreOptions::default(),
        }
    }

    /// One unit per cluster, in [`SortingOutput`] form ([`Self::sorter_result`],
    /// [`SorterResult::to_sorting_output`]: primary channel, *good* / *mua* labels, composite score).
    pub fn to_sorting_output(&self, probe: Option<SensorLayout>) -> SortingOutput {
        let mut out = self.sorter_result().to_sorting_output(probe);
        out.drift = self.drift.as_ref().map(|m| m.estimate(self.total_samples, self.sample_rate_hz));
        out
    }

    /// Unit `u`'s waveform: its mean features `[channels, n_pcs]` times `wPCA` (`[n_pcs, nt]`), on
    /// the channels with any feature; `None` when it covers none.
    fn unit_waveform(
        &self,
        u: usize,
        nt: usize,
        n_pcs: usize,
        channels: usize,
        count: usize,
    ) -> Option<WaveformTemplate> {
        let feat = &self.clusters.templates[u * channels * n_pcs..(u + 1) * channels * n_pcs];
        let wpca = &self.templates.wpca;
        let covered: Vec<usize> =
            (0..channels).filter(|&ch| feat[ch * n_pcs..(ch + 1) * n_pcs].iter().any(|&v| v != 0.0)).collect();
        if covered.is_empty() {
            return None;
        }
        let mut mean = vec![0.0f32; covered.len() * nt];
        for (row, &ch) in covered.iter().enumerate() {
            for p in 0..n_pcs {
                let f = feat[ch * n_pcs + p];
                for t in 0..nt {
                    mean[row * nt + t] += f * wpca[p * nt + t];
                }
            }
        }
        let std = vec![0.0f32; mean.len()];
        Some(WaveformTemplate::with_count(covered, nt, count, mean, std))
    }
}

/// Pass 1: fits the preprocessing of `plan` (filtering, whitening, channel delays) over `source`,
/// reporting [`STAGE_FIT`] to `progress`.
pub fn fit_preprocessing(
    client: &Client,
    source: &dyn RecordingSource,
    probe: &SensorLayout,
    plan: &RunPlan,
    progress: &dyn ProgressSink,
) -> DspResult<FittedPreprocessing> {
    let plan = &plan.resolved(source.info().sample_rate_hz());
    let _pinned = plan.config.reproducible.then(dspk_ops::base::compute::pin_tuned_choices);
    fit_with_stages(client, source, probe, plan, &Stages::new(progress, &[(STAGE_FIT, WINDOWS)]))
}

fn fit_with_stages(
    client: &Client,
    source: &dyn RecordingSource,
    probe: &SensorLayout,
    plan: &RunPlan,
    progress: &Stages<'_>,
) -> DspResult<FittedPreprocessing> {
    let info = source.info();
    let (channels, total, fs) = (info.channel_count(), info.samples, info.sample_rate_hz());
    let ks = &plan.config;
    if probe.total_channels() != channels {
        return Err(DspError::InvalidConfig(format!(
            "probe has {} sites, recording {channels} channels",
            probe.total_channels()
        )));
    }

    let mut stages = filter_stages(ks);
    let filtering = Pipeline::with_stages(stages.clone());
    let (settle_left, settle_right) = filtering.settling(fs).map_err(filter_error)?;
    let margin = (ks.nt + plan.max_channel_delay.unwrap_or(0)) as u64;
    let halos = (settle_left as u64 + margin, settle_right as u64 + margin);
    let schedule = ChunkSchedule::full_recording(total, ks.batch_size as u64, halos.0, halos.1);
    // Device buffers hold one window: refuse a batch size past the 32-bit index limit up front
    dspk_ops::base::compute::device_elements(
        "a window of [channels, samples]",
        &[channels, schedule.max_read_samples()],
    )?;

    // Upstream fits on `range(0, n_batches - 1, nskip)`: the last (partial) window is left out
    let fit_len = if schedule.len() > 1 { schedule.len() - 1 } else { schedule.len() };
    let fit_span = &schedule.windows()[..fit_len];
    let stride = learning_stride(ks.nskip);
    let fit_windows: Vec<HaloWindow> = fit_span.iter().step_by(stride).cloned().collect();

    let workspace = PipelineWorkspace::<f32>::new(client.clone(), filtering, channels, schedule.max_read_samples(), fs)
        .map_err(filter_error)?;
    let mut device = DeviceWindows::new(source, workspace, None);
    let mut second_moment = SecondMomentAccumulator::<f32>::new(client, channels);
    let mut delays = plan.max_channel_delay.map(|max_lag| ChannelDelayEstimator::new(client, channels, max_lag));
    let fit_total = fit_windows.len() as u64;
    let mut fit_done = 0u64;
    progress.report(STAGE_FIT, 0, fit_total);
    device.for_each_while(&fit_windows, |window, filtered| {
        second_moment.add(filtered, window.read_len(), window.valid_local.clone());
        if let Some(est) = delays.as_mut() {
            est.add(filtered, window.read_len(), window.valid_local.clone());
        }
        fit_done += 1;
        progress.report(STAGE_FIT, fit_done, fit_total);
        Ok(true)
    })?;

    let positions: Vec<[f32; 2]> = probe.sites().iter().map(|s| [s.position.x_um, s.position.y_um]).collect();
    let k = ks.whitening_range.min(channels);
    let whitening = SpatialWhitening::local_knn_from_covariance::<f32>(
        client,
        &second_moment.finish(),
        channels,
        &positions,
        k,
        WHITENING_EPSILON,
    );
    stages.push(PipelineStage::SpatialWhitening(whitening.clone()));
    let channel_delays = delays.map(|est| {
        let (delays, reference) = est.delays();
        ChannelDelays { delays, reference }
    });
    let settings = FitSettings::of(plan, info);
    Ok(FittedPreprocessing {
        settings,
        pipeline: Pipeline::with_stages(stages),
        whitening,
        channel_delays,
        schedule,
        halos,
    })
}

/// Fits Kilosort4 preprocessing (high-pass Butterworth, optional CAR, local whitening) over the
/// recording: the composable [`Pipeline`] and its [`SpatialWhitening`].
pub fn fit_kilosort4_preprocessing(
    client: &Client,
    source: &dyn RecordingSource,
    probe: &SensorLayout,
    ks: &Kilosort4Config,
) -> DspResult<(Pipeline, SpatialWhitening)> {
    let fitted = fit_preprocessing(client, source, probe, &RunPlan::kilosort4(ks), &dspk_ops::base::NoProgress)?;
    Ok((fitted.pipeline, fitted.whitening))
}

fn predefined_templates(plan: &RunPlan) -> DspResult<UniversalTemplates> {
    if let Some(templates) = &plan.templates {
        return Ok(templates.clone());
    }
    #[cfg(feature = "hub")]
    {
        // Downloaded from upstream's location and checked by SHA-256 (dspk-hub catalog)
        let path =
            dspk::hub::pull(dspk::hub::catalog::synapse::KILOSORT4_WTEMP).map_err(|e| DspError::Io(e.to_string()))?;
        UniversalTemplates::from_npz(&path)
    }
    #[cfg(not(feature = "hub"))]
    Err(DspError::InvalidConfig(
        "templates_from_data is off: pass predefined templates (RunPlan::templates, e.g. UniversalTemplates::from_npz) or enable the `hub` feature".into(),
    ))
}

/// Runs `plan` over `source` on `client`'s device, reporting its stages ([`STAGE_FIT`],
/// [`STAGE_CLIPS`], [`STAGE_TEMPLATES`], [`STAGE_DETECTION`], those the run has) to `progress`.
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
    names.push((STAGE_DETECTION, WINDOWS));
    names.push((STAGE_CLUSTERING, SECTIONS));
    names.push((STAGE_MATCHING, WINDOWS));
    names.push((STAGE_RECLUSTERING, SECTIONS));
    if ks.global_merge.enabled {
        names.push((STAGE_MERGES, UNITS));
    }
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
    let workspace = PipelineWorkspace::<f32>::new(client.clone(), fitted.pipeline.clone(), channels, max_window, fs)
        .map_err(filter_error)?;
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
    let windows = schedule.len() as u64;

    // 2b. Drift: universal-template spikes of every window, their depths and amplitudes, give each
    //     batch's shift (on the host: the spikes come back anyway); later passes are corrected on
    //     the device (`crate::drift`). Upstream detects twice as well.
    let drift = if ks.drift.enabled() {
        let mut drift_spikes = Vec::new();
        let mut seen = 0u64;
        stages.report(STAGE_DRIFT, 0, windows);
        device.for_each_while(schedule.windows(), |window, prepared| {
            for spike in detector.detect_for_drift(prepared, window.read_len())? {
                if window.remap_event(spike.sample).is_some() {
                    drift_spikes.push(crate::drift::DriftSpike {
                        batch: window.index,
                        y_um: spike.y_um,
                        amplitude: spike.amplitude,
                    });
                }
            }
            seen += 1;
            stages.report(STAGE_DRIFT, seen, windows);
            Ok(true)
        })?;
        let positions: Vec<[f32; 2]> = probe.sites().iter().map(|s| [s.position.x_um, s.position.y_um]).collect();
        let channel_y: Vec<f32> = positions.iter().map(|p| p[1]).collect();
        let model = crate::drift::estimate_drift(&drift_spikes, schedule.len(), &channel_y, ks.th_universal, &ks.drift);
        device.push_aligner(Box::new(crate::drift::DriftCorrector::new(
            client,
            model.clone(),
            &positions,
            ks.drift.sig_interp_um,
            max_window,
        )));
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
    let mut spikes = Vec::new();
    let mut detected = 0u64;
    stages.report(STAGE_DETECTION, 0, windows);
    device.for_each_while(schedule.windows(), |window, prepared| {
        for mut spike in detector.detect(prepared, window.read_len())? {
            if let Some(global) = window.remap_event(spike.sample) {
                spike.sample = global as usize;
                spikes.push(spike);
            }
        }
        detected += 1;
        stages.report(STAGE_DETECTION, detected, windows);
        Ok(true)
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
        let mut matched = Vec::new();
        let mut done = 0u64;
        stages.report(STAGE_MATCHING, 0, windows);
        device.for_each_while(schedule.windows(), |window, prepared| {
            for mut spike in matcher.match_window(prepared, window.read_len(), 0..window.read_len())? {
                if let Some(global) = window.remap_event(spike.sample) {
                    spike.sample = global as usize;
                    matched.push(spike);
                }
            }
            done += 1;
            stages.report(STAGE_MATCHING, done, windows);
            Ok(true)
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
    let keep = duplicate_mask(&spikes, &clusters.labels, window);
    let duplicates = keep.iter().filter(|&&k| !k).count();
    let (spikes, clusters) = if duplicates == 0 {
        (spikes, clusters)
    } else {
        let labels = clusters.labels.iter().zip(&keep).filter(|(_, k)| **k).map(|(&l, _)| l).collect();
        let spikes = spikes.into_iter().zip(&keep).filter(|(_, k)| **k).map(|(s, _)| s).collect();
        (spikes, SpikeClusters { labels, ..clusters })
    };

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

/// Universal templates learned from the clips of `device`'s windows: every `nskip`-th window, more
/// if too few clips (`report`: progress as the clips and templates stages; off when learning again
/// on drift-corrected windows).
fn learn_from_windows(
    client: &Client,
    device: &mut DeviceWindows<'_>,
    schedule: &ChunkSchedule,
    channels: usize,
    plan: &RunPlan,
    stages: &Stages<'_>,
    report: bool,
) -> DspResult<UniversalTemplates> {
    let ks = &plan.config;
    let say = |name: &str, done: u64, total: u64| {
        if report {
            stages.report(name, done, total);
        }
    };
    let clip_opts = ks.clip_options();
    let stride = learning_stride(ks.nskip);
    let (mut learning, mut rest) = (Vec::new(), Vec::new());
    for (i, window) in schedule.windows().iter().enumerate() {
        if i % stride == 0 { &mut learning } else { &mut rest }.push(window.clone());
    }
    let mut clips = Vec::new();
    // Clips are found on the host: the only full-window download, on learning windows only
    let collect = |prepared: &Handle, window: &HaloWindow, clips: &mut Vec<f32>| {
        // The prepared buffer is sized for the longest window: read only this window's part
        let x = buffer::download_prefix::<f32>(client, prepared.clone(), channels * window.read_len());
        extract_clips(&x, channels, window.read_len(), &clip_opts, clips);
        clips.len() / ks.nt
    };
    let mut scanned = 0u64;
    let planned = learning.len() as u64;
    // The total the last report used: the stage is closed explicitly only if it stopped short
    let mut reported_total = planned;
    say(STAGE_CLIPS, 0, planned);
    device.for_each_while(&learning, |window, prepared| {
        let more = collect(prepared, window, &mut clips) < MAX_CLIPS;
        scanned += 1;
        say(STAGE_CLIPS, scanned, planned);
        Ok(more)
    })?;
    // Too few clips at this stride: scan the other windows until there are enough
    let needed = plan.learn.n_templates.max(plan.learn.n_pcs);
    if clips.len() / ks.nt < needed {
        let extended = planned + rest.len() as u64;
        reported_total = extended;
        device.for_each_while(&rest, |window, prepared| {
            let more = collect(prepared, window, &mut clips) < needed;
            scanned += 1;
            say(STAGE_CLIPS, scanned, extended);
            Ok(more)
        })?;
    }
    // Stopped early (enough clips): end the stage at what was scanned
    if scanned < reported_total {
        say(STAGE_CLIPS, scanned, scanned);
    }
    learn_universal_templates_with_progress(client, &clips, ks.nt, &plan.learn, &mut |done, total| {
        say(STAGE_TEMPLATES, done, total)
    })
}

/// The filter chain of `ks`: its three switches, in this order: common average reference,
/// band-pass (a high-pass when there is no upper edge), notch. Invalid settings (an edge at or above Nyquist) are reported when the chain is
/// designed for the recording's rate, not dropped.
pub fn filter_stages(ks: &Kilosort4Config) -> Vec<PipelineStage> {
    let mut stages = Vec::new();
    // `invert_sign`: before anything else, as upstream
    if ks.invert_sign {
        stages.push(PipelineStage::Scale { alpha: -1.0, beta: 0.0 });
    }
    if ks.do_car {
        stages.push(PipelineStage::CommonAverageReference);
    }
    if ks.do_bandpass {
        let band = match ks.bandpass_high_hz {
            Some(high) => FilterBand::Bandpass(ks.bandpass_low_hz, high),
            None => FilterBand::Highpass(ks.bandpass_low_hz),
        };
        stages.push(PipelineStage::Filter(FilterSpec::butterworth(BANDPASS_ORDER, band)));
    }
    if ks.do_notch {
        stages.push(PipelineStage::Filter(FilterSpec::notch(ks.notch_hz, ks.notch_q)));
    }
    stages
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

#[cfg(test)]
mod tests {
    use super::*;
    use dspk_ops::base::SampleFormat;
    use dspk_ops::base::compute::{ComputeTarget, ComputeTask};

    /// Each sorter's defaults give its chain; every switch off gives none; an edge past Nyquist is
    /// an error, not dropped.
    #[test]
    fn filter_switches_build_the_chain() {
        let band =
            |low, high| PipelineStage::Filter(FilterSpec::butterworth(BANDPASS_ORDER, FilterBand::Bandpass(low, high)));
        let open = Kilosort4Config { bandpass_high_hz: None, ..Default::default() };
        assert_eq!(
            filter_stages(&open)[1],
            PipelineStage::Filter(FilterSpec::butterworth(BANDPASS_ORDER, FilterBand::Highpass(300.0))),
            "no upper edge: a high-pass"
        );
        assert_eq!(
            filter_stages(&Kilosort4Config::default()),
            vec![PipelineStage::CommonAverageReference, band(300.0, 6000.0)]
        );
        #[cfg(feature = "emusort")]
        {
            let emusort = crate::emusort::EmusortConfig::default().kilosort4();
            assert_eq!(filter_stages(&emusort), vec![band(300.0, 5000.0)]);
            let with_notch = Kilosort4Config { do_notch: true, ..emusort };
            assert_eq!(filter_stages(&with_notch)[1], PipelineStage::Filter(FilterSpec::notch(60.0, 30.0)));
        }
        let off = Kilosort4Config { do_car: false, do_bandpass: false, do_notch: false, ..Default::default() };
        assert!(filter_stages(&off).is_empty());
        let past_nyquist = Pipeline::with_stages(filter_stages(&Kilosort4Config::default()));
        assert!(past_nyquist.validate(10_000.0).is_err(), "6 kHz is above the 5 kHz Nyquist of 10 kHz");
    }

    #[test]
    fn duplicates_are_close_spikes_of_one_unit() {
        let spike = |sample: usize| UniversalSpike {
            sample,
            centre: 0,
            amplitude: 1.0,
            template: 0,
            size: 0,
            x_um: 0.0,
            y_um: 0.0,
            features: Vec::new(),
        };
        // Unit 0: 100, 105 (duplicate), 109 (9 after the kept 100: duplicate), 200; unit 1: 104
        let spikes: Vec<UniversalSpike> = [105, 100, 104, 200, 109].into_iter().map(spike).collect();
        let labels = [0u32, 0, 1, 0, 0];
        assert_eq!(duplicate_mask(&spikes, &labels, 10), vec![false, true, true, true, false]);
        assert_eq!(duplicate_mask(&spikes, &labels, 0), vec![true; 5]);
    }
    use dspk_synapse::io::synthetic::{SyntheticParams, SyntheticRecording};

    /// µV per stored step of the int16 test recording.
    const I16_GAIN: f32 = 0.25;

    /// A recording stored as int16 ([`I16_GAIN`] µV per step, per-channel offsets), with native
    /// stored reads.
    struct I16Recording {
        info: dspk_ops::base::RecordingInfo,
        data: Vec<i16>,
    }

    impl I16Recording {
        fn from(rec: &dyn RecordingSource) -> Self {
            let (channels, n) = (rec.info().channel_count(), rec.info().samples as usize);
            let mut values = vec![0.0f32; channels * n];
            rec.read(&(0..channels).collect::<Vec<_>>(), 0..n as u64, &mut values).unwrap();
            let offsets: Vec<f32> = (0..channels).map(|c| -300.0 + 20.0 * c as f32).collect();
            let data =
                values.iter().enumerate().map(|(i, v)| ((v - offsets[i / n]) / I16_GAIN).round() as i16).collect();
            let mut info = dspk_ops::base::RecordingInfo::new(
                "i16",
                channels,
                n as u64,
                rec.info().sample_rate,
                SampleFormat::I16,
                dspk_ops::base::MemoryOrder::ChannelMajor,
            )
            .with_gain(I16_GAIN, dspk_ops::base::SignalUnit::Microvolt);
            for (c, ch) in info.channels.iter_mut().enumerate() {
                ch.offset = offsets[c];
            }
            Self { info, data }
        }
    }

    impl RecordingSource for I16Recording {
        fn info(&self) -> &dspk_ops::base::RecordingInfo {
            &self.info
        }
        fn read(&self, channels: &[usize], samples: std::ops::Range<u64>, out: &mut [f32]) -> DspResult<()> {
            let n = dspk_ops::base::recording::check_read(&self.info, channels, &samples, out.len())?;
            let total = self.info.samples as usize;
            for (dst, &c) in out.chunks_exact_mut(n.max(1)).zip(channels) {
                let row = &self.data[c * total + samples.start as usize..c * total + samples.end as usize];
                for (o, &v) in dst.iter_mut().zip(row) {
                    *o = v as f32 * I16_GAIN + self.info.channels[c].offset;
                }
            }
            Ok(())
        }
        fn read_stored(&self, channels: &[usize], samples: std::ops::Range<u64>, out: &mut [u8]) -> DspResult<()> {
            let n = dspk_ops::base::recording::check_read_stored(&self.info, channels, &samples, out.len())?;
            let total = self.info.samples as usize;
            for (dst, &c) in out.chunks_exact_mut((2 * n).max(1)).zip(channels) {
                let row = &self.data[c * total + samples.start as usize..c * total + samples.end as usize];
                for (o, &v) in dst.chunks_exact_mut(2).zip(row) {
                    o.copy_from_slice(&v.to_le_bytes());
                }
            }
            Ok(())
        }
    }

    /// The same recording without stored reads (forces the `f32` upload).
    struct F32Only<'a>(&'a I16Recording);

    impl RecordingSource for F32Only<'_> {
        fn info(&self) -> &dspk_ops::base::RecordingInfo {
            self.0.info()
        }
        fn read(&self, channels: &[usize], samples: std::ops::Range<u64>, out: &mut [f32]) -> DspResult<()> {
            self.0.read(channels, samples, out)
        }
    }

    /// Uploading the stored int16 values (scaled on the device) finds the same spikes as uploading
    /// host-scaled `f32`.
    #[cfg(feature = "ks4")]
    #[test]
    fn stored_upload_matches_f32_upload() {
        let synthetic = SyntheticRecording::new(SyntheticParams {
            channels: 4,
            duration_sec: 1.0,
            sample_rate_hz: 30_000.0,
            ..Default::default()
        })
        .expect("synthetic recording");
        let rec = I16Recording::from(&synthetic);
        assert!(F32Only(&rec).read_stored(&[0], 0..1, &mut [0u8; 2]).is_err(), "the wrapper has no stored reads");
        let probe = SensorLayout::from_channel_arrays(
            "4ch",
            &[0, 1, 2, 3],
            &[[0.0, 0.0], [0.0, 25.0], [0.0, 50.0], [0.0, 75.0]],
            &[0, 0, 0, 0],
        )
        .expect("probe layout");
        let config = Kilosort4Config {
            batch_size: 1000,
            nskip: 1,
            whitening_range: 4,
            th_single_ch: vec![4.0],
            ..Default::default()
        };

        struct Task<'a>(&'a dyn RecordingSource, &'a SensorLayout, &'a Kilosort4Config);
        impl ComputeTask for Task<'_> {
            type Output = DspResult<Kilosort4Result>;
            fn run(self, client: Client) -> Self::Output {
                crate::Kilosort4::new(self.2.clone()).run(&client, self.0, self.1)
            }
        }
        let key = |r: &Kilosort4Result| r.spikes.iter().map(|s| (s.sample, s.centre, s.template)).collect::<Vec<_>>();
        if let Ok(target) = ComputeTarget::from_env() {
            let stored = target.run(Task(&rec, &probe, &config)).expect("compute target").expect("stored run");
            let scaled = target.run(Task(&F32Only(&rec), &probe, &config)).expect("compute target").expect("f32 run");
            assert!(!stored.spikes.is_empty(), "the recording has spikes");
            assert_eq!(key(&stored), key(&scaled));
        }
    }

    #[cfg(feature = "ks4")]
    #[test]
    fn kilosort4_runs_on_synthetic_recording() {
        let rec = SyntheticRecording::new(SyntheticParams {
            channels: 4,
            duration_sec: 1.0,
            sample_rate_hz: 30_000.0,
            ..Default::default()
        })
        .expect("synthetic recording");
        let probe = SensorLayout::from_channel_arrays(
            "4ch",
            &[0, 1, 2, 3],
            &[[0.0, 0.0], [0.0, 25.0], [0.0, 50.0], [0.0, 75.0]],
            &[0, 0, 0, 0],
        )
        .expect("probe layout");
        let config = Kilosort4Config {
            batch_size: 1000,
            nskip: 1,
            whitening_range: 4,
            th_single_ch: vec![4.0],
            ..Default::default()
        };

        struct Task<'a>(&'a dyn RecordingSource, &'a SensorLayout, &'a Kilosort4Config);
        impl ComputeTask for Task<'_> {
            type Output = DspResult<Kilosort4Result>;
            fn run(self, client: Client) -> Self::Output {
                crate::Kilosort4::new(self.2.clone()).run(&client, self.0, self.1)
            }
        }

        if let Ok(target) = ComputeTarget::from_env() {
            let res = target
                .run(Task(&rec, &probe, &config))
                .expect("compute target should run")
                .expect("runner should succeed");
            assert!(res.fitted.schedule.len() > 0);
            assert!(res.fitted.channel_delays.is_none());
            let sorting = res.to_sorting_output(Some(probe.clone()));
            assert_eq!(sorting.sorter_name, KILOSORT4_SORTER);
        }
    }
}
