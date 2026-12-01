//! Foundational primitives, timestamps, buffers, and masks for `dspk`.
//!
//! # Start here
//!
//! | Need | Look at |
//! |---|---|
//! | Choose a device | [`ComputeTarget`] (kitchen-compute's): `ComputeTarget::from_env()?.client()?` picks the backend named by `DSPK_BACKEND`, else the first usable one |
//! | Describe or read a recording | [`RecordingSource`], [`RecordingInfo`], [`MemoryRecording`] |
//! | Walk a recording larger than memory | [`ChunkSchedule`], [`HaloWindow`], [`WindowLoader`] |
//! | Exact sample rates and times | [`SampleRate`], [`RationalTime`], [`TimeRange`] |
//!
//! Guides: <https://neuro-kitchen.github.io/dsp-kitchen/>.

pub mod buffer;
#[cfg(feature = "compute")]
pub mod compute;
pub mod device;
pub mod error;
pub mod lease;
pub mod mask;
pub mod memory;
pub mod progress;
pub mod recording;
pub mod time;
pub mod window;

pub use buffer::{BufferLayout, MemoryOrder, SignalChunk};
pub use device::{ComputeError, ComputeTarget};
pub use error::{DspError, DspResult};
pub use mask::ChannelMask;
pub use progress::{NoProgress, ProgressEvent, ProgressSink};
pub use recording::{
    ChannelInfo, ChannelMap, ChannelMapFile, ChannelPair, MICROVOLTS_PER_VOLT, MemoryRecording, RecordingInfo,
    RecordingSource, RemappedSource, SampleFormat, SignalUnit, SlicedRecording, SyntheticParams, SyntheticRecording,
};
pub use time::{RationalTime, SampleRate, TimeRange};
pub use window::{ChunkSchedule, HaloWindow, WindowLoader};
