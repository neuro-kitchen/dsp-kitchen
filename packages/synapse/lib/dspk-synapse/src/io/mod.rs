//! Neural recordings ([`nwb`], [`spikeglx`], [`mtscomp`]: dspk sources on neuro-io's readers) and sortings on disk ([`sorting`]:
//! Phy / Kilosort, NWB units, `.sorting.zarr`), on top of `dspk-io` and neuro-io (host-side: no
//! device needed).
//!
//! [`open`], [`detect`], [`sources`] and [`open_source`] know every format of `dspk-io` plus the
//! neural ones ([`formats`]); `dspk::io::open` knows only the generic ones.

use std::path::Path;

use dspk::io::{Format, SourceEntry};
use dspk_ops::base::{DspResult, RecordingSource};

pub mod mtscomp;
pub mod nwb;
pub mod sorting;
pub mod spikeglx;

pub use mtscomp::MtscompRecording;
pub use nwb::NwbZarrRecording;
pub use spikeglx::SpikeGlxMeta;

static FORMATS: &[&dyn Format] = &[
    // NWB before generic Zarr: an NWB store is also a Zarr store
    &nwb::Nwb,
    #[cfg(not(target_family = "wasm"))]
    &dspk::io::generic::zarr_traces::ZarrTraces,
    // SpikeGLX before mtscomp: a SpikeGLX `.cbin` is read with its `.meta`
    &spikeglx::SpikeGlx,
    &mtscomp::Mtscomp,
    &dspk::io::generic::wav::Wav,
    &dspk::io::generic::raw::Raw,
];

/// Every compiled-in format, neural and generic, in detection order.
pub fn formats() -> &'static [&'static dyn Format] {
    FORMATS
}

/// The format of `path` among [`formats`].
pub fn detect(path: &Path) -> DspResult<&'static dyn Format> {
    dspk::io::core::detect_in(formats(), path)
}

/// Opens the default source of `path` (see [`Format::open_default`]).
pub fn open(path: &Path) -> DspResult<Box<dyn RecordingSource>> {
    detect(path)?.open_default(path)
}

/// Every source of `path`, from metadata only.
pub fn sources(path: &Path) -> DspResult<Vec<SourceEntry>> {
    detect(path)?.sources(path)
}

/// Opens source `id` of `path` (an id from [`sources`]).
pub fn open_source(path: &Path, id: &str) -> DspResult<Box<dyn RecordingSource>> {
    detect(path)?.open(path, id)
}
