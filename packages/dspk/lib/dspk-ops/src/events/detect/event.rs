use serde::{Deserialize, Serialize};

use crate::base::DspResult;

/// An event found on one channel: where it is and how large (a spike, a beat, a burst onset).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SpikeEvent {
    pub channel_id: usize,
    pub sample_index: u64,
    pub peak_amplitude_uv: f32,
}

/// Adds `channel`'s peaks (`(sample, value)`, samples counted from `offset`).
pub(super) fn push_events(
    events: &mut Vec<SpikeEvent>,
    channel: usize,
    offset: u64,
    peaks: impl IntoIterator<Item = (usize, f32)>,
) {
    events.extend(peaks.into_iter().map(|(t, value)| SpikeEvent {
        channel_id: channel,
        sample_index: offset + t as u64,
        peak_amplitude_uv: value,
    }));
}

/// `events` by sample, then channel.
pub(super) fn sort_events(mut events: Vec<SpikeEvent>) -> Vec<SpikeEvent> {
    events.sort_by_key(|s| (s.sample_index, s.channel_id));
    events
}

/// A detector: `[channels, samples]` (channel-major) in, the events found on each channel out.
pub trait SpikeDetector: Send + Sync {
    fn detect(&self, data: &[f32], channels: usize, samples: usize, sample_rate_hz: f64) -> DspResult<Vec<SpikeEvent>>;
}
