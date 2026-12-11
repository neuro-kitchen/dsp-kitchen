//! Preparing continuous multi-channel signals for viewing, wherever the viewer runs: a local
//! app next to the recording, or a remote viewer served over the network (dspk-stream carries
//! what this crate produces).
//!
//! - [`envelope`]: the min/max reduction (`[min, max]` per column keeps every spike peak visible
//!   at any zoom), on the host and (feature `device`, on by default with `wgpu`) on a CubeCL
//!   device.
//! - [`view`]: what a viewer asks for ([`View`]) and gets ([`Envelope`]), locally or remotely.
//! - [`pyramid`]: the min/max pyramid of a whole recording (in memory or in a file) and its
//!   background builder.
//! - [`signal`]: a signal as a viewer sees it ([`SignalBackend`]): [`LocalSignal`] (a recording
//!   and its pyramid in this process), or a remote session (dspk-stream) answering the same views.
//! - [`scene`]: any of those as a kitchen scene store's `DenseSource`.
//!
//! Rendering and UI belong to the app; transport to dspk-stream; file formats to dspk-io.

pub mod envelope;
pub mod pool;
pub mod pyramid;
mod read;
pub mod scene;
pub mod signal;
pub mod view;

pub use envelope::{Block, Columns, min_max_decimate, min_max_decimate_into};
#[cfg(feature = "view-gpu")]
pub use envelope::{PointwiseMap, envelope_launch, envelope_launch_mapped, envelope_on_device, envelope_pairs};
pub use pyramid::{
    FILE_BASE, FILE_BYTES, MEMORY_BASE, MEMORY_BYTES, OnProgress, Progress, Pyramid, PyramidBuilder, PyramidIdentity,
    cache_dir, drv_pyramid_path, new_uuid, prune_drv, pyramid_path, recording_uuid, sized_base,
};
pub use signal::{FILE_PYRAMID_MIN_BYTES, LocalSignal, SignalBackend, StoredSignal};
pub use view::{Envelope, RAW_BLOCK_VALUES, View};
