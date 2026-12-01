//! mtscomp-compressed recordings (`.cbin` + `.ch`), the format of IBL's public raw data, decoded
//! by neuro-io (plan 52, rule 5).
//!
//! The `.ch` JSON lists chunk boundaries (in samples) and byte offsets. Each chunk is an int16
//! `[samples, channels]` block, differenced along time (and optionally channels), serialized in
//! `chunk_order` (`F` = channel-major within the chunk) and zlib-compressed. Chunks decode
//! independently: a read decodes the chunks it overlaps in parallel and keeps them for the next
//! read (sequential and overlapping reads share their boundary chunks).

use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use dspk::io::core::Format;
use dspk::io::core::sources::{SourceEntry, require_main, single_source};
use dspk::io::neuro::NeuroRecording;
use dspk_ops::base::{DspResult, RecordingInfo, RecordingSource};

/// An mtscomp `.cbin` (with its `.ch` index), decoded by neuro-io, as a dspk source. Its values are
/// int16 counts until [`Self::with_info`] gives the scale (a SpikeGLX `.meta`'s).
pub struct MtscompRecording(NeuroRecording);

impl MtscompRecording {
    /// The `.ch` index next to `cbin`.
    pub fn ch_path(cbin: &Path) -> PathBuf {
        neuro_io::spikeglx::MtscompRecording::ch_path(cbin)
    }

    pub fn open(cbin: &Path) -> DspResult<Self> {
        let rec = neuro_io::spikeglx::MtscompRecording::open(cbin)?;
        Ok(Self(NeuroRecording::new(Arc::new(rec))?))
    }

    /// The same file with `info`'s names, gains and metadata (its samples kept).
    pub fn with_info(self, info: RecordingInfo) -> DspResult<Self> {
        Ok(Self(self.0.with_info(info)?))
    }
}

impl RecordingSource for MtscompRecording {
    fn info(&self) -> &RecordingInfo {
        self.0.info()
    }

    fn read(&self, channels: &[usize], samples: Range<u64>, out: &mut [f32]) -> DspResult<()> {
        self.0.read(channels, samples, out)
    }

    fn read_stored(&self, channels: &[usize], samples: Range<u64>, out: &mut [u8]) -> DspResult<()> {
        self.0.read_stored(channels, samples, out)
    }

    fn chunk_samples(&self) -> Option<u64> {
        self.0.chunk_samples()
    }
}

pub struct Mtscomp;

impl Format for Mtscomp {
    fn name(&self) -> &'static str {
        "mtscomp"
    }

    fn detect(&self, path: &Path) -> bool {
        path.is_file() && path.extension().is_some_and(|e| e == "cbin")
    }

    fn sources(&self, path: &Path) -> DspResult<Vec<SourceEntry>> {
        Ok(vec![single_source(&MtscompRecording::open(path)?)])
    }

    fn open(&self, path: &Path, id: &str) -> DspResult<Box<dyn RecordingSource>> {
        require_main(path, id)?;
        self.open_default(path)
    }

    fn open_default(&self, path: &Path) -> DspResult<Box<dyn RecordingSource>> {
        Ok(Box::new(MtscompRecording::open(path)?))
    }
}
