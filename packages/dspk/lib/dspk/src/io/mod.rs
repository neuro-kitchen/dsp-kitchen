//! Recording file formats for `dspk`.
//!
//! Every format implements [`dspk_ops::base::RecordingSource`], so callers read bounded chunks of any
//! recording without knowing how it is stored, and [`Format`], so [`open`] can pick the reader
//! from the path ([`registry::formats`]).
//!
//! - [`core`]: the [`Format`] trait, detection and opening, source listing, chunk cache.
//!   Out-of-core window streaming is `dspk_ops::base::WindowLoader`.
//! - [`container`]: storage containers shared by every format (binary codecs, …).
//! - [`form`]: the form of a JSON file, read when it is older and refused when it is newer.
//! - [`written`]: when a recording was last written, for whatever keeps something of it.
//! - [`generic`]: domain-independent recording formats (raw binary, Zarr `/traces`).
//!
//! Neural-recording formats (NWB, SpikeGLX, mtscomp, Phy, probes) live in `dspk-synapse` (`dspk_synapse::io`).

pub mod channel_map;
pub mod container;
pub mod core;
pub mod form;
pub mod generic;
/// Live sources (recordings that grow while read): not in a browser page (threads, sockets, files).
#[cfg(all(feature = "live-source", not(target_family = "wasm")))]
pub mod live;
pub mod neuro;
pub mod registry;
#[cfg(any(test, feature = "test-support"))]
pub mod test_support;
pub mod written;

pub use crate::io::core::{
    CachedRecording, Format, MergeInput, MergedRecording, SourceEntry, SourceKind, default_source, detect, open,
    open_source, sources,
};
pub use channel_map::{channel_map_toml, parse_channel_map, read_channel_map};
pub use generic::raw::{ByteSource, MemoryBytes, RawParams, RawRecording, write_raw};
pub use generic::wav::{WavLayout, open_wav, wav_from_source};
#[cfg(any(not(feature = "zarr"), target_family = "wasm"))]
pub use generic::zarr_options::ZarrWriter;
pub use generic::zarr_options::{DEFAULT_PARALLEL_WRITES, DEFAULT_ZARR_COMPRESSION, ZarrCompression, ZarrOptions};
#[cfg(feature = "zarr-read")]
pub use generic::zarr_traces::{ByteSourceStore, ZarrRecording};
#[cfg(all(feature = "zarr", not(target_family = "wasm")))]
pub use generic::zarr_traces::{ZarrWriter, write_zarr};
pub use registry::formats;
