//! A signal as a viewer sees it ([`SignalBackend`]), wherever it lives: [`LocalSignal`] is a
//! recording in this process with its pyramid and background builder; a remote session
//! (dspk-stream) answers the same [`View`]s over the network. A viewer (an app) only asks for views
//! and draws the [`Envelope`]s it gets.

use std::ops::Range;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use dspk_ops::base::{DspResult, RecordingInfo, RecordingSource};

use crate::view::pyramid::{
    FILE_BASE, MEMORY_BASE, OnProgress, Progress, Pyramid, PyramidBuilder, PyramidIdentity, pyramid_path,
};
use crate::view::view::{Envelope, RAW_BLOCK_VALUES, View};

/// Recordings with at least this many stored bytes keep their pyramid in a file next to them
/// (built once, nearest the view first, resumable across restarts); smaller ones keep it in
/// memory for the session.
pub const FILE_PYRAMID_MIN_BYTES: u64 = 1 << 20;

/// What a viewer needs from a signal. Calls block; viewers call them from worker threads.
pub trait SignalBackend: Send + Sync {
    /// The recording's description (channels, samples, exact rate and start, units).
    fn info(&self) -> &RecordingInfo;

    /// The contents of `view` into `out` (its buffer is reused). Zoomed-out columns not built yet
    /// are NaN and `complete` is false: ask again after [`Self::watch`] reports progress.
    fn view(&self, view: &View, out: &mut Envelope) -> DspResult<()>;

    /// [`Self::view`], stopping early when `cancel` is set (a newer frame superseded this one).
    fn view_cancellable(&self, view: &View, out: &mut Envelope, cancel: &AtomicBool) -> DspResult<()> {
        if cancel.load(Ordering::Relaxed) {
            return Ok(());
        }
        self.view(view, out)
    }

    /// Samples `samples` of `channels`, channel-major (e.g. the value under the cursor).
    fn read(&self, channels: &[usize], samples: Range<u64>, out: &mut [f32]) -> DspResult<()>;

    /// The reader will ask for `samples` next ([`Self::read`]): a signal that computes may read its
    /// recording meanwhile. A hint; the default does nothing.
    fn read_ahead(&self, _samples: Range<u64>) {}

    /// The viewer's clock plays at `speed` (seconds of recording a second; told every frame while
    /// it plays): a signal that computes may compute ahead in that direction. A hint; the default
    /// does nothing.
    fn playing(&self, _speed: f64) {}

    /// Whether `count` windows of `len` samples of every channel can stay where this signal is
    /// computed, for [`Self::read_pieces`] to cut again and again.
    fn keeps_windows(&self, _len: u64, _count: usize) -> bool {
        false
    }

    /// Pieces of one channel, `len` samples from each of `starts`, all inside `window`, one after
    /// another into `out`: a signal computed on the device cuts them there and keeps the window, so
    /// the next channel's are quick. `Ok(false)` (nothing written): read the window instead.
    fn read_pieces(
        &self,
        _channel: usize,
        _window: Range<u64>,
        _starts: &[u64],
        _len: usize,
        _out: &mut Vec<f32>,
    ) -> DspResult<bool> {
        Ok(false)
    }

    /// The viewer looks at sample `sample`: zoomed-out data there is prepared first.
    fn focus(&self, sample: u64);

    /// Prepares the zoomed-out data of samples `start..end` now, blocking until it is ready (for
    /// a single exact image, e.g. a snapshot; viewers use [`Self::focus`]).
    fn prepare(&self, start: u64, end: u64) -> DspResult<()>;

    /// Samples whose zoomed-out data is ready, of all (`done == total` once complete).
    fn progress(&self) -> Progress;

    /// Calls `on_progress` whenever more zoomed-out data is ready.
    fn watch(&self, on_progress: OnProgress);

    /// Whether each of `columns` equal parts of the recording has its zoomed-out data (a map of
    /// the overview under a timeline). The default assumes it builds from the start.
    fn built(&self, columns: usize) -> Vec<bool> {
        let p = self.progress();
        let total = p.total.max(1);
        (0..columns).map(|x| p.done >= total || (x as u64 + 1) * total <= p.done * columns as u64).collect()
    }
}

/// A recording in this process, its min/max [`Pyramid`] (a file for recordings of at least
/// [`FILE_PYRAMID_MIN_BYTES`], else memory) and the builder that fills it in the background,
/// nearest the focus first. The recording is read once to build the pyramid, while views already
/// draw from it.
pub struct LocalSignal {
    source: Arc<dyn RecordingSource>,
    pyramid: Arc<Pyramid>,
    builder: PyramidBuilder,
    cancel: Arc<AtomicBool>,
    /// Samples built so far.
    done: Arc<AtomicU64>,
    listeners: Arc<Mutex<Vec<OnProgress>>>,
}

impl LocalSignal {
    /// `source`, with the pyramid of source `id` of the recording file `path` when given: the
    /// complete file next to it, else (large recordings) a new file there, else memory.
    pub fn open(source: Arc<dyn RecordingSource>, recording: Option<(&Path, &str)>) -> DspResult<Self> {
        let pyramid = Self::choose_pyramid(source.as_ref(), recording)?;
        let done = pyramid.done_samples();
        Ok(Self {
            source,
            pyramid: Arc::new(pyramid),
            builder: PyramidBuilder::default(),
            cancel: Arc::new(AtomicBool::new(false)),
            done: Arc::new(AtomicU64::new(done)),
            listeners: Arc::new(Mutex::new(Vec::new())),
        })
    }

    fn choose_pyramid(source: &dyn RecordingSource, recording: Option<(&Path, &str)>) -> DspResult<Pyramid> {
        let Some((path, id)) = recording else { return Pyramid::in_memory(source, MEMORY_BASE) };
        let identity = PyramidIdentity::of(path, id, source)?;
        let file = pyramid_path(path, id);
        if let Some(complete) = Pyramid::open_file(&file, &identity, FILE_BASE)? {
            return Ok(complete);
        }
        if source.info().data_bytes() < FILE_PYRAMID_MIN_BYTES {
            return Pyramid::in_memory(source, MEMORY_BASE);
        }
        match Pyramid::create_file(&file, &identity, FILE_BASE) {
            Ok(pyramid) => Ok(pyramid),
            Err(e) => {
                tracing::warn!("cannot write {}: {e}; keeping the min/max pyramid in memory", file.display());
                Pyramid::in_memory(source, MEMORY_BASE)
            }
        }
    }

    /// The recording.
    pub fn source(&self) -> &Arc<dyn RecordingSource> {
        &self.source
    }

    /// The pyramid (complete or filling).
    pub fn pyramid(&self) -> &Arc<Pyramid> {
        &self.pyramid
    }
}

impl SignalBackend for LocalSignal {
    fn info(&self) -> &RecordingInfo {
        self.source.info()
    }

    fn view(&self, view: &View, out: &mut Envelope) -> DspResult<()> {
        view.read_into(self.source.as_ref(), Some(&self.pyramid), out)
    }

    fn read(&self, channels: &[usize], samples: Range<u64>, out: &mut [f32]) -> DspResult<()> {
        self.source.read(channels, samples, out)
    }

    fn focus(&self, sample: u64) {
        if self.pyramid.is_complete() {
            return;
        }
        let (done, listeners) = (self.done.clone(), self.listeners.clone());
        let on_progress: OnProgress = Arc::new(move |p: Progress| {
            done.store(p.done, Ordering::Relaxed);
            for listener in listeners.lock().expect("listeners lock").iter() {
                listener(p.clone());
            }
        });
        // Starts once; later calls only move the focus
        self.builder.run(self.source.clone(), self.pyramid.clone(), sample, self.cancel.clone(), on_progress);
    }

    fn prepare(&self, start: u64, end: u64) -> DspResult<()> {
        let end = end.min(self.source.info().samples);
        if start < end {
            self.pyramid.fill(self.source.as_ref(), start, end, RAW_BLOCK_VALUES, || false)?;
        }
        Ok(())
    }

    fn progress(&self) -> Progress {
        Progress { filled: 0..0, done: self.done.load(Ordering::Relaxed), total: self.source.info().samples }
    }

    fn built(&self, columns: usize) -> Vec<bool> {
        self.pyramid.built_columns(columns)
    }

    fn watch(&self, on_progress: OnProgress) {
        self.listeners.lock().expect("listeners lock").push(on_progress);
    }
}

impl Drop for LocalSignal {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dspk_ops::base::MemoryRecording;

    #[test]
    fn small_recordings_keep_the_pyramid_in_memory_and_fill_it() {
        let data: Vec<f32> = (0..2 * 50_000).map(|i| ((i * 7919) % 101) as f32).collect();
        let source: Arc<dyn RecordingSource> = Arc::new(MemoryRecording::new("s", data, 2, 1000.0).unwrap());
        let signal = LocalSignal::open(source, None).unwrap();
        assert!(signal.pyramid().path().is_none());
        assert_eq!(signal.progress().done, 0);
        let (tx, rx) = std::sync::mpsc::channel();
        signal.watch(Arc::new(move |p: Progress| {
            if p.done == p.total {
                let _ = tx.send(());
            }
        }));
        signal.focus(25_000);
        rx.recv_timeout(std::time::Duration::from_secs(30)).expect("pyramid filled");
        assert!(signal.pyramid().is_complete());
        let mut out = Envelope::Samples(Vec::new());
        signal.view(&View { channels: vec![1], start: 0, end: 50_000, width: 10 }, &mut out).unwrap();
        assert!(matches!(out, Envelope::Columns { complete: true, .. }));
    }
}

/// A recording read as it is, with a pyramid someone else builds (or none): what a server holds
/// for a recording it serves, and what a processed signal falls back to for channels outside its
/// chain and windows too long to process. It steers no builder and reports itself complete.
pub struct StoredSignal {
    source: Arc<dyn RecordingSource>,
    pyramid: Option<Arc<Pyramid>>,
}

impl StoredSignal {
    pub fn new(source: Arc<dyn RecordingSource>, pyramid: Option<Arc<Pyramid>>) -> Self {
        Self { source, pyramid }
    }
}

impl SignalBackend for StoredSignal {
    fn info(&self) -> &RecordingInfo {
        self.source.info()
    }

    fn view(&self, view: &View, out: &mut Envelope) -> DspResult<()> {
        view.read_into(self.source.as_ref(), self.pyramid.as_deref(), out)
    }

    fn read(&self, channels: &[usize], samples: Range<u64>, out: &mut [f32]) -> DspResult<()> {
        self.source.read(channels, samples, out)
    }

    fn focus(&self, _sample: u64) {}

    fn prepare(&self, _start: u64, _end: u64) -> DspResult<()> {
        Ok(())
    }

    fn progress(&self) -> Progress {
        let total = self.source.info().samples;
        Progress { filled: 0..0, done: total, total }
    }

    fn watch(&self, _on_progress: OnProgress) {}
}
