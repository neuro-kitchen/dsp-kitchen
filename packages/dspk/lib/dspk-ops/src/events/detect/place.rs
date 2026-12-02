//! Where NEO and adaptive detection run, for a trace on the host.

use cubecl::prelude::*;

use super::{
    AdaptiveThresholdDetector, NeoSpikeDetector, SpikeDetector, SpikeEvent, detect_spikes_neo,
    execute_detect_spikes_adaptive, execute_detect_spikes_neo,
};
use crate::base::DspResult;
use crate::core::buffer;

kitchen_math::way! {
    /// Where a detector runs; both places find the same spikes. `Auto` is the device on a GPU
    /// (measured 2026-12-02 on cuda and wgpu, upload included: NEO 2.2 to 3.4 times faster,
    /// adaptive 2.8 to 5.5 times) and the host on the CPU runtime (the device code is more than
    /// twice as slow there).
    pub enum DetectPlace {
        /// On the host, channel by channel.
        Host = "host",
        /// On the device, the trace uploaded first.
        Device = "device",
    }
}

impl DetectPlace {
    /// Whether to run on the device behind `client`.
    fn device(self, client: &Client) -> bool {
        match self {
            // Only the CPU runtime reports CPU cores
            Self::Auto => kitchen_math::way::auto_allowed() && client.properties().hardware.num_cpu_cores.is_none(),
            Self::Host => false,
            Self::Device => true,
        }
    }
}

/// [`detect_spikes_neo`], run where `place` says.
pub fn detect_spikes_neo_with(
    client: &Client,
    data: &[f32],
    channels: usize,
    samples: usize,
    sample_rate_hz: f64,
    settings: &NeoSpikeDetector,
    place: DetectPlace,
) -> Vec<SpikeEvent> {
    assert_eq!(data.len(), channels * samples);
    if data.is_empty() || !place.device(client) {
        return detect_spikes_neo(data, channels, samples, sample_rate_hz, settings);
    }
    let trace = buffer::upload(client, data);
    execute_detect_spikes_neo(client, &trace, channels, samples, sample_rate_hz, settings)
}

/// [`AdaptiveThresholdDetector`]'s detection, run where `place` says.
pub fn detect_spikes_adaptive_with(
    client: &Client,
    data: &[f32],
    channels: usize,
    samples: usize,
    sample_rate_hz: f64,
    settings: &AdaptiveThresholdDetector,
    place: DetectPlace,
) -> DspResult<Vec<SpikeEvent>> {
    assert_eq!(data.len(), channels * samples);
    if data.is_empty() || !place.device(client) {
        return settings.detect(data, channels, samples, sample_rate_hz);
    }
    let trace = buffer::upload(client, data);
    Ok(execute_detect_spikes_adaptive(client, &trace, channels, samples, sample_rate_hz, settings))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::base::compute::ComputeTarget;

    #[test]
    fn every_place_finds_the_same_spikes() {
        let (channels, samples, fs) = (3usize, 6_000usize, 30_000.0);
        let x = super::super::test_trace(channels, samples);
        let (neo, adaptive) = (NeoSpikeDetector::default(), AdaptiveThresholdDetector::default());
        let want_neo = detect_spikes_neo(&x, channels, samples, fs, &neo);
        let want_adaptive = adaptive.detect(&x, channels, samples, fs).unwrap();
        for target in ComputeTarget::for_tests() {
            let Ok(client) = target.client() else { continue };
            assert_eq!(DetectPlace::Auto.device(&client), target.name() != "cpu", "{}", target.name());
            for &(place, name) in DetectPlace::ALL {
                let got = detect_spikes_neo_with(&client, &x, channels, samples, fs, &neo, place);
                assert_eq!(got, want_neo, "neo {name} {}", target.name());
                let got = detect_spikes_adaptive_with(&client, &x, channels, samples, fs, &adaptive, place).unwrap();
                assert_eq!(got, want_adaptive, "adaptive {name} {}", target.name());
            }
        }
    }
}
