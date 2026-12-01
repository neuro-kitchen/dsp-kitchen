//! Spike detection over a whole recording, in bounded memory (out of core, not real time): the
//! detection sink on dspk-ops' window runner ([`dspk_ops::stages::walk`](mod@dspk_ops::stages::walk)) — crossings, spatial
//! dedup, snippets, running per-channel templates and locations — and its settings.

pub mod config;
mod device_tests;
pub mod runner;

pub use config::{SINC_RESAMPLE_MARGIN, StreamingDetectionConfig};
pub use runner::{StreamingDetectionResult, StreamingDetector, calibrate_noise};
