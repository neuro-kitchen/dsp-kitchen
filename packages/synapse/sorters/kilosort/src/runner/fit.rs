//! Pass 1: the filter chain and the whitening and channel delays fitted after it.

use cubecl::prelude::Client;
use dspk_ops::base::progress::Stages;
use dspk_ops::base::{ChunkSchedule, DspResult, HaloWindow, ProgressSink, RecordingSource};
use dspk_ops::filter::{FilterBand, FilterSpec};
use dspk_ops::linalg::SecondMomentAccumulator;
use dspk_ops::spatial::SpatialWhitening;
use dspk_ops::stages::windows::DeviceWindows;
use dspk_ops::stages::{ChainWorkspace, Stage, StageChain};
use dspk_synapse::probe::{SensorLayout, check_channel_count, positions_xy};

use super::plan::{ChannelDelays, FitSettings, FittedPreprocessing, RunPlan, learning_stride};
use super::{STAGE_FIT, WINDOWS};
use crate::Kilosort4Config;
use crate::delays::ChannelDelayEstimator;

/// Butterworth order of the band-pass (per edge): Kilosort4's high-pass order.
pub const BANDPASS_ORDER: usize = 3;

/// Regularization added to covariance eigenvalues before local whitening. Checked 2026-10-08
/// against Kilosort4's saved `whitening_mat_dat.npy` (test Neuropixels file): the covariance
/// eigenvalues it implies are 11–277 (int16 units²), so ε changes them by < 10⁻⁷ and any ε ≤ 10⁻³
/// whitens the same.
pub const WHITENING_EPSILON: f32 = 1e-6;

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

pub(super) fn fit_with_stages(
    client: &Client,
    source: &dyn RecordingSource,
    probe: &SensorLayout,
    plan: &RunPlan,
    progress: &Stages<'_>,
) -> DspResult<FittedPreprocessing> {
    let info = source.info();
    let (channels, total, fs) = (info.channel_count(), info.samples, info.sample_rate_hz());
    let ks = &plan.config;
    check_channel_count(probe, channels)?;

    let mut stages = filter_stages(ks);
    let filtering = StageChain::with_stages(stages.clone());
    let (settle_left, settle_right) = filtering.settling(fs)?;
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

    let workspace = ChainWorkspace::<f32>::new(client.clone(), filtering, channels, schedule.max_read_samples(), fs)?;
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

    let positions = positions_xy(probe);
    let k = ks.whitening_range.min(channels);
    let whitening = SpatialWhitening::local_knn_from_covariance::<f32>(
        client,
        &second_moment.finish(),
        channels,
        &positions,
        k,
        WHITENING_EPSILON,
    );
    stages.push(Stage::SpatialWhitening(whitening.clone()));
    let channel_delays = delays.map(|est| {
        let (delays, reference) = est.delays();
        ChannelDelays { delays, reference }
    });
    let settings = FitSettings::of(plan, info);
    Ok(FittedPreprocessing {
        settings,
        pipeline: StageChain::with_stages(stages),
        whitening,
        channel_delays,
        schedule,
        halos,
    })
}

/// The filter chain of `ks`: its three switches, in this order: common average reference,
/// band-pass (a high-pass when there is no upper edge), notch. Invalid settings (an edge at or above Nyquist) are reported when the chain is
/// designed for the recording's rate, not dropped.
pub fn filter_stages(ks: &Kilosort4Config) -> Vec<Stage> {
    let mut stages = Vec::new();
    // `invert_sign`: before anything else, as upstream
    if ks.invert_sign {
        stages.push(Stage::Scale { alpha: -1.0, beta: 0.0 });
    }
    if ks.do_car {
        stages.push(Stage::CommonAverageReference);
    }
    if ks.do_bandpass {
        let band = match ks.bandpass_high_hz {
            Some(high) => FilterBand::Bandpass(ks.bandpass_low_hz, high),
            None => FilterBand::Highpass(ks.bandpass_low_hz),
        };
        stages.push(Stage::Filter(FilterSpec::butterworth(BANDPASS_ORDER, band)));
    }
    if ks.do_notch {
        stages.push(Stage::Filter(FilterSpec::notch(ks.notch_hz, ks.notch_q)));
    }
    stages
}
