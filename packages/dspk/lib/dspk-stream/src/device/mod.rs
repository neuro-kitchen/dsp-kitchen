//! A dspk device: what runs next to a sensor (a container, a Raspberry Pi).
//!
//! - One live source ([`config::SourceConfig`]: the generator, the minimal sensor format, a
//!   replayed file).
//! - One chain: a `dspk-pipeline` spec checked for live input (`dspk_pipeline::live`), run block
//!   by block; its named outputs are taps.
//! - Runs: a recording stores the raw data (`raw.zarr`), derived taps marked `record`, and
//!   `session-live.jsonl`; a preview stores nothing. A lost connection never stops a run.
//! - Clients: one director, many viewers, over the live protocol (`crate::live`).
//!
//! The `dspk-device` program runs one; `dspk device` (dspk-cli, feature `device`) runs the same.
//! Design: `.tasks/next/40_realtime-protocol.md` in the repository's notes.

pub mod config;
pub mod contract;
pub mod coordinator;
pub mod device;
pub mod jpegxs;
pub mod recordings;
pub mod revisions;
pub mod serve;
pub mod session_db;
pub mod sources;
pub mod taps;
pub mod video_source;
pub mod vulkan_video;

pub use config::{DEFAULT_PORT, DeviceConfig, SourceConfig, StorageMode, VideoReplayConfig};
pub use contract::{ActuatorPort, DeviceContract, Modality};
pub use coordinator::{CoordinatorConfig, RigCoordinator, RigDeviceEndpoint};
pub use device::LiveDevice;
pub use revisions::{PipelineRevision, RevisionLog};
pub use serve::{Listening, serve};
pub use session_db::{SessionEventRow, TimelineBinRow, TursoSessionDb, VideoFrameIndexRow};
pub use video_source::{AnnexBFrame, Mp4AnnexBSource, VideoStreamMeta};
