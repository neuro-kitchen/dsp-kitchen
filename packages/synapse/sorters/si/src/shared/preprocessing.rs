//! Preprocessing of a run: Bessel band-pass, common median reference, whitening fitted on evenly
//! spaced chunks, and each channel's noise level after it.

use cubecl::prelude::Client;
use dspk_ops::base::{ChunkSchedule, DspResult, HaloWindow, RecordingSource};
use dspk_ops::filter::{FilterBand, FilterSpec};
use dspk_ops::linalg::SecondMomentAccumulator;
use dspk_ops::math::execute_channel_mad;
use dspk_ops::spatial::SpatialWhitening;
use dspk_ops::stages::windows::{DeviceWindows, spread_windows};
use dspk_ops::stages::{ChainWorkspace, Stage, StageChain};
use dspk_synapse::detection::MAD_TO_SIGMA;

/// The filter chain's settings.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FilterSettings {
    /// Lower and upper edge (Hz; `None`: a high-pass); no filter when the band is `None`.
    pub band: Option<(f64, Option<f64>)>,
    pub order: usize,
    /// Fewest channels for the common median reference; `None`: off.
    pub common_reference_min_channels: Option<usize>,
}

impl FilterSettings {
    /// Bessel band-pass, then the common median reference on enough channels.
    pub fn stages(&self, channels: usize) -> Vec<Stage> {
        let mut stages = Vec::new();
        if let Some((low, high)) = self.band {
            let band = match high {
                Some(high) => FilterBand::Bandpass(low, high),
                None => FilterBand::Highpass(low),
            };
            stages.push(Stage::Filter(FilterSpec::bessel(self.order, band)));
        }
        if self.common_reference_min_channels.is_some_and(|min| channels >= min) {
            stages.push(Stage::CommonMedianReference);
        }
        stages
    }
}

/// Evenly spaced pieces of the recording: how many, and their length (samples).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Chunks {
    pub count: usize,
    pub samples: u64,
}

/// Whitening: local over `radius_um`, or global (`None`), fitted on `chunks`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WhiteningSettings {
    pub radius_um: Option<f32>,
    pub epsilon: f32,
    pub chunks: Chunks,
}

/// What [`fit`] fits.
#[derive(Debug, Clone)]
pub struct PreprocessingSettings {
    /// The stages before whitening ([`FilterSettings::stages`]).
    pub filters: Vec<Stage>,
    pub whitening: Option<WhiteningSettings>,
    pub noise: Chunks,
    /// Samples a window owns.
    pub window: u64,
    /// Samples the sorter needs on each side of a window, beyond the filters' settling.
    pub margin: u64,
}

/// A recording ready to stream through its fitted preprocessing.
pub struct Preprocessed<'a> {
    pub device: DeviceWindows<'a>,
    pub pipeline: StageChain,
    /// Per channel: the mean over chunks of its median absolute deviation (σ units).
    pub noise_levels: Vec<f64>,
    /// The whole recording, in order.
    pub windows: Vec<HaloWindow>,
    /// Samples read before and after each window.
    pub halos: (u64, u64),
}

/// Fits the whitening and measures the noise levels; `report` gets the whitening's chunks as done
/// / total.
pub fn fit<'a>(
    client: &Client,
    source: &'a dyn RecordingSource,
    positions: &[[f32; 2]],
    settings: PreprocessingSettings,
    mut report: impl FnMut(u64, u64),
) -> DspResult<Preprocessed<'a>> {
    let info = source.info();
    let (channels, total, fs) = (info.channel_count(), info.samples, info.sample_rate_hz());
    let PreprocessingSettings { filters: mut stages, whitening, noise, window, margin } = settings;
    let filtering = StageChain::with_stages(stages.clone());
    let (settle_l, settle_r) = filtering.settling(fs)?;
    let halos = (settle_l as u64 + margin, settle_r as u64 + margin);
    let max_read = (window + halos.0 + halos.1).min(total) as usize;
    dspk_ops::base::compute::device_elements("a window of [channels, samples]", &[channels, max_read])?;
    if let Some(whiten) = whitening {
        let windows =
            spread_windows(total, whiten.chunks.count, whiten.chunks.samples, (settle_l as u64, settle_r as u64));
        let read = windows.iter().map(HaloWindow::read_len).max().unwrap_or(1);
        let workspace = ChainWorkspace::<f32>::new(client.clone(), filtering.clone(), channels, read, fs)?;
        let mut device = DeviceWindows::new(source, workspace, None);
        let mut moment = SecondMomentAccumulator::<f32>::new(client, channels);
        let mut done = 0u64;
        device.for_each_while(&windows, |w, filtered| {
            moment.add(filtered, w.read_len(), w.valid_local.clone());
            done += 1;
            report(done, windows.len() as u64);
            Ok(true)
        })?;
        let cov = moment.finish();
        let w = match whiten.radius_um {
            Some(r) => SpatialWhitening::local_radius_from_covariance(&cov, channels, positions, r, whiten.epsilon),
            None => SpatialWhitening::zca_from_covariance::<f32>(client, &cov, channels, whiten.epsilon),
        };
        stages.push(Stage::SpatialWhitening(w));
    }
    let pipeline = StageChain::with_stages(stages);
    let workspace = ChainWorkspace::<f32>::new(client.clone(), pipeline.clone(), channels, max_read, fs)?;
    let mut device = DeviceWindows::new(source, workspace, None);
    let noise_levels =
        noise_levels(client, &mut device, channels, &spread_windows(total, noise.count, noise.samples, halos))?;
    let windows = ChunkSchedule::full_recording(total, window, halos.0, halos.1).windows().to_vec();
    Ok(Preprocessed { device, pipeline, noise_levels, windows, halos })
}

/// Each channel's median absolute deviation (σ units) per window, averaged over `windows`.
fn noise_levels(
    client: &Client,
    device: &mut DeviceWindows<'_>,
    channels: usize,
    windows: &[HaloWindow],
) -> DspResult<Vec<f64>> {
    let mut sum = vec![0.0f64; channels];
    device.for_each_while(windows, |w, prepared| {
        // On the device, over the window's own samples: only the values return
        let mad = execute_channel_mad::<f32>(client, prepared, channels, w.read_len(), w.valid_local.clone());
        for (sum, m) in sum.iter_mut().zip(mad) {
            *sum += m / MAD_TO_SIGMA;
        }
        Ok(true)
    })?;
    Ok(sum.iter().map(|s| s / windows.len() as f64).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filter_stages_follow_the_settings() {
        let s = FilterSettings { band: Some((150.0, Some(6000.0))), order: 2, common_reference_min_channels: Some(32) };
        assert!(matches!(s.stages(32)[..], [Stage::Filter(_), Stage::CommonMedianReference]));
        assert!(matches!(s.stages(31)[..], [Stage::Filter(_)]));
        assert!(matches!(FilterSettings { band: None, ..s }.stages(32)[..], [Stage::CommonMedianReference]));
        assert!(FilterSettings { band: None, common_reference_min_channels: None, ..s }.stages(64).is_empty());
    }
}
