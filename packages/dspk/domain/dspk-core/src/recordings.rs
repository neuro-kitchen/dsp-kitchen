//! The recordings of a core ([`Recordings`]): opened once, as stored or processed, for everybody
//! who reads them.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::SystemTime;

use dspk::io::core::detect_in;
use dspk::io::{CachedRecording, Format, SourceEntry, default_source};
use dspk::view::SignalBackend;
use dspk_ops::base::{ComputeTarget, DspResult, RecordingInfo, RecordingSource, lease};
use dspk_pipeline::view::{DRV_CACHE_BYTES, DrvCache, ProcessedChains, ProcessedSignal};
use kitchen_client::Reply;

use crate::failed;
use crate::views::Signals;

/// Recordings kept open; the one asked for longest ago goes first.
const KEPT: usize = 4;

/// Decoded chunks kept per recording stored in chunks: views and reads near each other decode each
/// once.
const CHUNK_CACHE_BYTES: usize = 16 << 20;

/// The recordings open now. A recording is the same object for everybody until its file changes,
/// so what is computed from it can be kept by it.
pub struct Recordings {
    formats: Vec<&'static dyn Format>,
    /// The one asked for last is last.
    open: Mutex<Vec<Open>>,
    /// The files processing leaves beside a recording, within one size.
    drv_cache: Arc<DrvCache>,
}

struct Open {
    path: PathBuf,
    /// The source's id.
    source: String,
    /// It is the one read when none is named.
    default: bool,
    /// The file's time and size when it was opened.
    stamp: Option<(SystemTime, u64)>,
    stored: Arc<dyn RecordingSource>,
    /// Its signals, stored and processed, as views and readers share them.
    signals: Arc<Signals>,
    /// The one read last, as a recording.
    processed: Option<(Arc<ProcessedSignal>, Arc<dyn RecordingSource>)>,
}

impl Open {
    /// Whether it is the source asked for as `source`.
    fn is(&self, source: &str) -> bool {
        self.source == source || (source.is_empty() && self.default)
    }
}

/// A processed signal read as a recording.
struct Processed(Arc<ProcessedSignal>);

impl RecordingSource for Processed {
    fn info(&self) -> &RecordingInfo {
        self.0.info()
    }

    fn read(&self, channels: &[usize], samples: std::ops::Range<u64>, out: &mut [f32]) -> DspResult<()> {
        self.0.read(channels, samples, out)
    }
}

/// When the recording was last written, and its size.
fn stamp(path: &Path) -> Option<(SystemTime, u64)> {
    Some((dspk::io::written::written_at(path)?, std::fs::metadata(path).ok()?.len()))
}

impl Recordings {
    /// Recordings read by `formats`, asked in this order.
    pub(crate) fn new(formats: Vec<&'static dyn Format>) -> Arc<Self> {
        let drv_cache = DrvCache::new(DRV_CACHE_BYTES);
        let recordings = Arc::new(Self { formats, open: Mutex::default(), drv_cache });
        // A sort takes the GPU: the signals kept go (the next reader makes its own)
        let weak = Arc::downgrade(&recordings);
        lease::on_release(move || {
            if let Some(recordings) = weak.upgrade() {
                recordings.release();
            }
        });
        recordings
    }

    fn open(&self) -> MutexGuard<'_, Vec<Open>> {
        self.open.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The format that reads `path`.
    ///
    /// # Errors
    ///
    /// `io` for a file that is not there, `invalid` for one that no format knows.
    pub fn format(&self, path: &Path) -> Reply<&'static dyn Format> {
        detect_in(&self.formats, path).map_err(failed)
    }

    /// The signal `source` of the recording at `path` (none: its default), opened for whoever asks
    /// alone: a run reads it from its beginning to its end.
    pub fn opened(&self, path: &Path, source: Option<&str>) -> DspResult<Box<dyn RecordingSource>> {
        let format = detect_in(&self.formats, path)?;
        match source {
            Some(source) => format.open(path, source),
            None => format.open_default(path),
        }
    }

    /// Whether a format reads `path` (from its path and small files).
    pub(crate) fn reads(&self, path: &Path) -> Option<&'static dyn Format> {
        self.formats.iter().copied().find(|f| f.detect(path))
    }

    /// The signals of the recording at `path`, and which is read when none is named.
    ///
    /// # Errors
    ///
    /// As [`Self::format`], and those of reading the file.
    pub fn sources(&self, path: &Path) -> Reply<(Vec<SourceEntry>, Option<String>)> {
        let sources = self.format(path)?.sources(path).map_err(failed)?;
        let default = default_source(&sources).map(|s| s.id.clone());
        Ok((sources, default))
    }

    /// The signal `source` of the recording at `path` as stored (`""`: its default).
    ///
    /// # Errors
    ///
    /// As [`Self::format`], and those of opening the file.
    pub fn stored(&self, path: &Path, source: &str) -> Reply<Arc<dyn RecordingSource>> {
        self.with(path, source, |open| open.stored.clone())
    }

    /// The same with `ops` applied (pipeline nodes in JSON, in order; none: as stored), on the
    /// device in use. The same ops give the same object. The first call may take seconds (a
    /// whitening is fitted): see [`on_the_gpu`].
    ///
    /// # Errors
    ///
    /// Those of [`Self::stored`], and `invalid` for ops that cannot be applied.
    pub fn processed(&self, path: &Path, source: &str, ops: &[String]) -> Reply<Arc<dyn RecordingSource>> {
        if ops.is_empty() {
            return self.stored(path, source);
        }
        // Not with the list locked: others read meanwhile
        let signal = self.signals(path, source)?.with_ops(ops)?;
        self.with(path, source, |open| match &open.processed {
            Some((made, recording)) if Arc::ptr_eq(made, &signal) => recording.clone(),
            _ => {
                let recording: Arc<dyn RecordingSource> = Arc::new(Processed(signal.clone()));
                open.processed = Some((signal.clone(), recording.clone()));
                recording
            }
        })
    }

    /// The signals of the source `source` (`""`: the default) of the recording at `path`: what
    /// views are drawn from.
    pub(crate) fn signals(&self, path: &Path, source: &str) -> Reply<Arc<Signals>> {
        self.with(path, source, |open| open.signals.clone())
    }

    /// Lets go of what the processed signals hold on the device.
    fn release(&self) {
        for open in self.open().iter_mut() {
            open.processed = None;
            open.signals.release();
        }
    }

    /// `take` of the open recording, opened now when it is not, or when its file changed since.
    fn with<T>(&self, path: &Path, source: &str, take: impl FnOnce(&mut Open) -> T) -> Reply<T> {
        let mut open = self.open();
        let now = stamp(path);
        if let Some(at) = open.iter().position(|o| o.path == path && o.is(source)) {
            let mut found = open.remove(at);
            if found.stamp == now {
                let taken = take(&mut found);
                open.push(found);
                return Ok(taken);
            }
        }
        let format = self.format(path)?;
        let stored = if source.is_empty() { format.open_default(path) } else { format.open(path, source) };
        let stored = CachedRecording::wrap(stored.map_err(failed)?, CHUNK_CACHE_BYTES);
        let stored: Arc<dyn RecordingSource> = stored.into();
        // By its id either way: one overview for a source, however it was named
        let default = format.sources(path).ok().and_then(|s| default_source(&s).map(|s| s.id.clone()));
        let is_default = source.is_empty() || default.as_deref() == Some(source);
        let source = if source.is_empty() { default.unwrap_or_default() } else { source.to_string() };
        self.drv_cache.opened(path);
        let chains = ProcessedChains::for_recording(path).with_drv_cache(self.drv_cache.clone());
        let mut opened = Open {
            path: path.to_path_buf(),
            source: source.clone(),
            default: is_default,
            stamp: now,
            stored: stored.clone(),
            signals: Arc::new(Signals::new(path.to_path_buf(), source, stored, Arc::new(chains))),
            processed: None,
        };
        let taken = take(&mut opened);
        if open.len() >= KEPT {
            open.remove(0);
        }
        open.push(opened);
        Ok(taken)
    }
}

/// Runs `read`, which reads a signal through the device for a view or an answer: on the GPU, or
/// on the CPU while a sort holds it. What it held on the GPU goes back to the driver after, so
/// another program finds it free.
pub fn on_the_gpu<T>(read: impl FnOnce() -> T) -> T {
    let gpu = lease::interactive();
    let answer = if gpu.is_none() { dspk_ops::base::device::with_target(ComputeTarget::Cpu, read) } else { read() };
    drop(gpu);
    dspk_ops::base::compute::release_device_memory();
    answer
}
