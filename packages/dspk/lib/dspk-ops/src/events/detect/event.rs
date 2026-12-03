use serde::{Deserialize, Serialize};

use crate::base::DspResult;

/// An event found on one channel: where it is and how large (a spike, a beat, a burst onset).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SpikeEvent {
    pub channel_id: usize,
    pub sample_index: u64,
    pub peak_amplitude_uv: f32,
}

/// A detector: `[channels, samples]` (channel-major) in, the events found on each channel out.
pub trait SpikeDetector: Send + Sync {
    fn detect(&self, data: &[f32], channels: usize, samples: usize, sample_rate_hz: f64) -> DspResult<Vec<SpikeEvent>>;
}
