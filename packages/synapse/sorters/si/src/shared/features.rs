//! The peaks kept for clustering and their sparse SVD features: components fitted on a subset's
//! own-channel waveforms, then every peak projected on them over its channel's neighbours.

use std::ops::Range;

use cubecl::prelude::Client;
use dspk_ops::base::{DspResult, HaloWindow};
use dspk_ops::core::buffer;
use dspk_ops::stages::windows::{DeviceWindows, snippet_fits};
use dspk_synapse::clustering::{SubsampleOptions, subsample_peaks};
use dspk_synapse::features::{ChannelNeighbourhoods, LocalSvd};

use super::PeakWaveforms;

/// Peaks in time order: global sample and channel of each.
#[derive(Debug, Clone, Default)]
pub struct SelectedPeaks {
    pub samples: Vec<u64>,
    pub channels: Vec<u32>,
}

impl SelectedPeaks {
    /// At most `n_peaks` of the peaks at `samples` on `channels`, drawn uniformly with `seed`.
    pub fn uniform(samples: &[u64], channels: &[usize], n_peaks: usize, seed: u64) -> Self {
        let chosen = subsample_peaks(samples, channels, &SubsampleOptions { n_peaks, per_channel: false, seed });
        Self {
            samples: chosen.iter().map(|&i| samples[i]).collect(),
            channels: chosen.iter().map(|&i| channels[i] as u32).collect(),
        }
    }

    pub fn len(&self) -> usize {
        self.samples.len()
    }

    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }

    /// Indices of the peaks `window` owns.
    pub fn in_window(&self, window: &HaloWindow) -> Range<usize> {
        let before = |t: u64| self.samples.partition_point(|&s| s < t);
        before(window.valid_global.start)..before(window.valid_global.end)
    }
}

/// Settings of [`peak_features`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FeatureSettings {
    /// Samples of the waveforms before and after the peak.
    pub before: usize,
    pub after: usize,
    pub components: usize,
    /// Channels this far (µm) from a peak's channel get features.
    pub radius_um: f32,
    /// Most peaks the components are fitted on.
    pub fit_peaks: usize,
    pub seed: u64,
}

/// Sparse features of every peak.
pub struct PeakFeatures {
    pub svd: LocalSvd,
    pub neighbourhoods: ChannelNeighbourhoods,
    /// `[peaks, components, max_neighbours]`.
    pub data: Vec<f32>,
}

/// The features of `peaks`, in two passes over `windows`; `report` counts the second.
pub fn peak_features(
    client: &Client,
    device: &mut DeviceWindows<'_>,
    windows: &[HaloWindow],
    positions: &[[f32; 2]],
    peaks: &SelectedPeaks,
    settings: &FeatureSettings,
    mut report: impl FnMut(u64),
) -> DspResult<PeakFeatures> {
    let &FeatureSettings { before, after, components, radius_um, fit_peaks, seed } = settings;
    let peak_channels: Vec<usize> = peaks.channels.iter().map(|&c| c as usize).collect();
    let fit = SelectedPeaks::uniform(&peaks.samples, &peak_channels, fit_peaks, seed);
    let mut waves = PeakWaveforms::new(positions, 0.0, before, after);
    device.for_each_while(windows, |w, prepared| {
        let (s, c): (Vec<u32>, Vec<u32>) = fit
            .in_window(w)
            .map(|i| ((fit.samples[i] - w.read_global.start) as u32, fit.channels[i]))
            .filter(|&(s, _)| snippet_fits(s as usize, before, after, w.read_len()))
            .unzip();
        waves.extract(client, prepared, w.read_len(), &s, &c);
        Ok(true)
    })?;
    let rows: Vec<f32> = (0..waves.len()).flat_map(|i| waves.row(i).to_vec()).collect();
    let svd = LocalSvd::fit_rows(&rows, before + after, before, components);
    drop(waves);
    let neighbourhoods = ChannelNeighbourhoods::within_radius(positions, radius_um);
    let row = components * neighbourhoods.max_neighbours;
    let mut data = vec![0.0f32; peaks.len() * row];
    let mut done = 0u64;
    device.for_each_while(windows, |w, prepared| {
        let r = peaks.in_window(w);
        if !r.is_empty() {
            let s: Vec<u32> = r.clone().map(|i| (peaks.samples[i] - w.read_global.start) as u32).collect();
            let c = &peaks.channels[r.clone()];
            let h = svd.transform(client, prepared, positions.len(), w.read_len(), &s, c, &neighbourhoods);
            data[r.start * row..r.end * row].copy_from_slice(&buffer::download_prefix::<f32>(client, h, s.len() * row));
        }
        done += 1;
        report(done);
        Ok(true)
    })?;
    Ok(PeakFeatures { svd, neighbourhoods, data })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_window_owns_the_peaks_in_its_valid_range() {
        let peaks = SelectedPeaks { samples: vec![5, 10, 19, 20, 40], channels: vec![0; 5] };
        assert_eq!(peaks.in_window(&HaloWindow::around(0, 10..20, 8, 8, 100)), 1..3);
        assert!(peaks.in_window(&HaloWindow::around(0, 50..60, 8, 8, 100)).is_empty());
    }
}
