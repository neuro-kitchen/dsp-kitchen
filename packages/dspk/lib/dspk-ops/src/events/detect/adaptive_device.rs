//! [`super::adaptive`] on a trace already in device memory: each block's noise level and candidate
//! peaks on the device; the smoothed threshold, one number per channel and block, on the host.

use cubecl::prelude::*;
use cubecl::server::Handle;

use super::adaptive::{AdaptiveThresholdDetector, MIN_BLOCK_SAMPLES, MIN_SIGMA, MIN_SMOOTHING_ALPHA};
use super::flat_peaks::settle_flat_peaks;
use super::spacing::SpikeSpacing;
use super::threshold::SpikeEvent;
use crate::core::buffer;
use crate::math::execute_channel_noise_std;
use crate::peaks::{Polarity, find_peak_candidates};

/// [`AdaptiveThresholdDetector`] on the `[channels, samples]` float32 device trace `trace`.
pub fn execute_detect_spikes_adaptive(
    client: &Client,
    trace: &Handle,
    channels: usize,
    samples: usize,
    sample_rate_hz: f64,
    settings: &AdaptiveThresholdDetector,
) -> Vec<SpikeEvent> {
    if channels == 0 || samples < 3 {
        return Vec::new();
    }
    let block = ((sample_rate_hz * settings.block_duration_ms * 1e-3).round() as usize)
        .clamp(MIN_BLOCK_SAMPLES, samples.max(MIN_BLOCK_SAMPLES));
    let alpha = settings.smoothing_alpha.clamp(MIN_SMOOTHING_ALPHA, 1.0);
    // Each block's threshold of every channel, and the lowest of each channel
    let mut running: Vec<f32> = Vec::new();
    let mut thresholds: Vec<Vec<f32>> = Vec::new();
    for start in (0..samples).step_by(block) {
        let end = (start + block).min(samples);
        let local = execute_channel_noise_std::<f32>(client, trace, channels, samples, start..end);
        if running.is_empty() {
            running = local.iter().map(|&s| (s as f32).max(MIN_SIGMA)).collect();
        }
        for (sigma, &s) in running.iter_mut().zip(&local) {
            if s > 0.0 {
                *sigma = (1.0 - alpha) * *sigma + alpha * s as f32;
            }
        }
        thresholds.push(running.iter().map(|s| settings.threshold_factor * s).collect());
    }
    let lowest: Vec<f32> =
        (0..channels).map(|ch| thresholds.iter().map(|t| t[ch]).fold(f32::INFINITY, f32::min)).collect();
    let heights = buffer::upload(client, &lowest);
    let polarity: Polarity = settings.polarity.into();
    let found = find_peak_candidates::<f32>(client, trace, &heights, channels, samples, 1..samples - 1, polarity);
    let candidates: Vec<Vec<(usize, f32, f32)>> = settle_flat_peaks(client, trace, channels, samples, &found, polarity)
        .into_iter()
        .enumerate()
        .map(|(ch, list)| {
            list.into_iter()
                .filter(|&(t, v)| v.abs() >= thresholds[t / block][ch])
                .map(|(t, v)| (t, v.abs(), v))
                .collect()
        })
        .collect();
    let spacing = SpikeSpacing::from_ms(settings.refractory_ms, sample_rate_hz, settings.distance_rule);
    let mut events = Vec::new();
    for (ch, list) in candidates.into_iter().enumerate() {
        events.extend(spacing.select(list).into_iter().map(|(t, _, v)| SpikeEvent {
            channel_id: ch,
            sample_index: t as u64,
            peak_amplitude_uv: v,
        }));
    }
    events.sort_by_key(|s| (s.sample_index, s.channel_id));
    events
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::base::compute::ComputeTarget;
    use crate::events::detect::SpikeDetector;

    /// The host's spikes on a noisy trace without flat peaks, on every runtime.
    #[test]
    fn device_adaptive_finds_the_host_spikes() {
        let (channels, samples) = (3usize, 6_000usize);
        // As they are, and coarse whole numbers (flat peaks of every length)
        let fine = super::super::test_trace(channels, samples);
        let coarse: Vec<f32> = fine.iter().map(|v| (v / 4.0).round()).collect();
        for x in [fine, coarse] {
            let settings = AdaptiveThresholdDetector::default();
            let want = settings.detect(&x, channels, samples, 30_000.0).unwrap();
            assert!(!want.is_empty());
            for target in ComputeTarget::for_tests() {
                let Ok(client) = target.client() else { continue };
                let trace = buffer::upload(&client, &x);
                let got = execute_detect_spikes_adaptive(&client, &trace, channels, samples, 30_000.0, &settings);
                assert_eq!(got, want, "{}", target.name());
            }
        }
    }
}
