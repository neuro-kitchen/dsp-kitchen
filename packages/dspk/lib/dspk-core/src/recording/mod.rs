//! Format-independent continuous recordings: descriptor, chunked read trait, in-memory source, and lazy slicing.
//!
//! File formats implement [`RecordingSource`] in `dspk-io`; processing and UI code read through
//! the trait and never depend on a concrete format.

pub mod format;
pub mod info;
pub mod memory;
pub mod remap;
pub mod slice;
pub mod source;
pub mod synthetic;
pub mod unit;

pub use format::{SampleFormat, f16_to_f32, f32_to_f16};
pub use info::{ChannelInfo, RecordingInfo};
pub use memory::MemoryRecording;
pub use remap::{ChannelMap, ChannelMapFile, ChannelPair, DEFAULT_CHANNEL_BASE, RemappedSource};
pub use slice::SlicedRecording;
pub use source::{RecordingSource, check_read, check_read_stored};
pub use synthetic::{SyntheticParams, SyntheticRecording};
pub use unit::{MICROVOLTS_PER_VOLT, SignalUnit};
