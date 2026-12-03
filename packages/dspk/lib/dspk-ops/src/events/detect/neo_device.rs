//! [`super::neo`] on a trace already in device memory: energy, noise level and candidate peaks on the
//! device; only candidates and the voltages around them come back.

use cubecl::prelude::*;
use cubecl::server::Handle;

use super::flat_peaks::settle_flat_peaks;
use super::kernels::neo_energy::neo_energy_kernel;
use super::neo::{NeoSpikeDetector, TROUGH_SEARCH_SAMPLES};
use super::spacing::SpikeSpacing;
use super::threshold::SpikeEvent;
use crate::base::compute::LaunchGeometry;
use crate::core::{buffer, layout::gather_points};
use crate::math::execute_channel_noise_std;
use crate::peaks::{Polarity, find_peak_candidates};

/// [`super::detect_spikes_neo`] of the `[channels, samples]` float32 device trace `trace`.
pub fn execute_detect_spikes_neo(
    client: &Client,
    trace: &Handle,
    channels: usize,
    samples: usize,
    sample_rate_hz: f64,
    settings: &NeoSpikeDetector,
) -> Vec<SpikeEvent> {
    if channels == 0 || samples < 3 {
        return Vec::new();
    }
    let total = channels * samples;
    let psi = buffer::empty::<f32>(client, total);
    let geom = LaunchGeometry::channels_samples(client, channels, samples);
    // SAFETY: both buffers hold `channels · samples` values
    unsafe {
        neo_energy_kernel::launch::<f32>(
            client,
            geom.cube_count,
            geom.cube_dim,
            BufferArg::from_raw_parts(trace.clone(), total),
            BufferArg::from_raw_parts(psi.clone(), total),
            channels as u32,
            samples as u32,
        );
    }
    let sigma = execute_channel_noise_std::<f32>(client, &psi, channels, samples, 0..samples);
    // A channel without noise gives no spikes: no energy reaches its height
    let heights: Vec<f32> =
        sigma.iter().map(|&s| if s > 0.0 { settings.threshold_factor * s as f32 } else { f32::MAX }).collect();
    let heights = buffer::upload(client, &heights);
    let found =
        find_peak_candidates::<f32>(client, &psi, &heights, channels, samples, 1..samples - 1, Polarity::Positive);

    let found = settle_flat_peaks(client, &psi, channels, samples, &found, Polarity::Positive);

    // The voltages around every candidate, clamped to the trace
    let side = TROUGH_SEARCH_SAMPLES as i64;
    let width = 2 * TROUGH_SEARCH_SAMPLES + 1;
    let near = |t: u32, k: i64| (t as i64 + k).clamp(0, samples as i64 - 1) as u32;
    let (mut rows, mut at) = (Vec::new(), Vec::new());
    for ch in 0..channels {
        for &(t, _) in &found[ch] {
            let t = t as u32;
            for k in -side..=side {
                rows.push(ch as u32);
                at.push(near(t, k));
            }
        }
    }
    let volts = gather_points(client, trace, &rows, &at, total, samples);
    let spacing = SpikeSpacing::from_ms(settings.refractory_ms, sample_rate_hz, settings.distance_rule);
    let mut events = Vec::new();
    let mut next = 0;
    for ch in 0..channels {
        let mut candidates = Vec::new();
        for &(t, energy) in &found[ch] {
            let t = t as u32;
            let v = &volts[next..next + width];
            next += width;
            if v[TROUGH_SEARCH_SAMPLES] < 0.0 {
                let k = (0..width).min_by(|&a, &b| v[a].total_cmp(&v[b])).unwrap_or(TROUGH_SEARCH_SAMPLES);
                candidates.push((near(t, k as i64 - side) as usize, energy, v[k]));
            }
        }
        events.extend(spacing.select(candidates).into_iter().map(|(t, _, v)| SpikeEvent {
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

    /// The host's spikes on a noisy trace without flat peaks, on every runtime.
    #[test]
    fn device_neo_finds_the_host_spikes() {
        let (channels, samples) = (3usize, 6_000usize);
        // As they are, and coarse whole numbers (flat peaks of every length)
        let fine = super::super::test_trace(channels, samples);
        let coarse: Vec<f32> = fine.iter().map(|v| (v / 4.0).round()).collect();
        for x in [fine, coarse] {
            let settings = NeoSpikeDetector::default();
            let want = super::super::detect_spikes_neo(&x, channels, samples, 30_000.0, &settings);
            assert!(!want.is_empty());
            for target in ComputeTarget::for_tests() {
                let Ok(client) = target.client() else { continue };
                let trace = buffer::upload(&client, &x);
                let got = execute_detect_spikes_neo(&client, &trace, channels, samples, 30_000.0, &settings);
                assert_eq!(got, want, "{}", target.name());
            }
        }
    }
}
