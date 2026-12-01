//! Neural recordings as dspk sources: NWB acquisition series, SpikeGLX runs, mtscomp `.cbin` files.
//! neuro-io parses the files; these modules give dspk's `RecordingSource` and `Format`.

pub mod mtscomp;
pub mod nwb;
pub mod spikeglx;

pub use mtscomp::MtscompRecording;
pub use nwb::NwbZarrRecording;
pub use spikeglx::SpikeGlxMeta;
