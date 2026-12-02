//! [`super::adaptive`] on a trace already in device memory: each block's noise level and candidate
//! peaks on the device; the smoothed threshold, one number per channel and block, on the host. Flat
//! peaks are taken at their first sample, the host's at their middle one.

use cubecl::prelude::*;
use cubecl::server::Handle;

use super::adaptive::{AdaptiveThresholdDetector, MIN_BLOCK_SAMPLES, MIN_SIGMA, MIN_SMOOTHING_ALPHA};
use super::spacing::SpikeSpacing;
use super::threshold::SpikeEvent;
use crate::core::buffer;
use crate::math::execute_channel_noise_std;
use crate::peaks::find_peak_candidates;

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
    let mut running: Vec<f32> = Vec::new();
    let mut candidates: Vec<Vec<(usize, f32, f32)>> = vec![Vec::new(); channels];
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
        // The ends of the trace are never peaks
        let scan = start.max(1)..end.min(samples - 1);
        if scan.is_empty() {
            continue;
        }
        let heights: Vec<f32> = running.iter().map(|s| settings.threshold_factor * s).collect();
        let heights = buffer::upload(client, &heights);
        let found =
            find_peak_candidates::<f32>(client, trace, &heights, channels, samples, scan, settings.polarity.into());
        for (ch, list) in candidates.iter_mut().enumerate() {
            let (times, values) = found.channel(ch);
            list.extend(times.iter().zip(values).map(|(&t, &v)| (t as usize, v.abs(), v)));
        }
    }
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
        let x = super::super::test_trace(channels, samples);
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
