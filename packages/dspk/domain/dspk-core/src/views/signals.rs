//! The signals of one open recording: as stored, with its overview, and its chains.

use std::ops::Range;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

use dspk::view::{Envelope, LocalSignal, SignalBackend, View};
use dspk_ops::base::{DspError, DspResult, MemoryOrder, RecordingInfo, RecordingSource};
use dspk_pipeline::view::{ProcessedChains, ProcessedSignal};
use kitchen_client::{Cancel, Processing, Reply, RuntimeError, TellOverview};

use super::overviews::Told;
use super::turns::Turns;
use super::{cancelled, still_wanted};
use crate::failed;

/// Chains kept per recording: a screen's views. What they hold on the device is bounded apart, by
/// dspk-pipeline's device budget.
const KEPT: usize = 8;

/// Nobody looked yet.
const NOWHERE: u64 = u64::MAX;

/// The signals of one source of an open recording. The same for everybody until its file changes.
pub(crate) struct Signals {
    path: PathBuf,
    /// The source's id.
    source: String,
    recording: Arc<dyn RecordingSource>,
    chains: Arc<ProcessedChains>,
    /// As stored, opened by the first who looks: that makes the overview's file.
    stored: OnceLock<Result<Arc<LocalSignal>, String>>,
    overview: Arc<Told>,
    looked_at: AtomicU64,
    made: Mutex<Kept>,
}

#[derive(Default)]
struct Kept {
    /// Whether the chains were made while the GPU was another's.
    on_cpu: bool,
    /// The one asked for last is last.
    chains: Vec<(Processing, Arc<Slot>)>,
}

/// One chain, made once by the first view that asks: later views of it wait there, views of other
/// chains do not.
type Slot = OnceLock<Result<Arc<Made>, String>>;

/// A chain's signal, and what goes with it.
pub(crate) struct Made {
    pub(crate) signal: Arc<ProcessedSignal>,
    pub(crate) turns: Arc<Turns>,
    overview: Arc<Told>,
}

impl Made {
    pub(crate) fn watch(&self, tell: TellOverview) {
        let signal: Arc<dyn SignalBackend> = self.signal.clone();
        self.overview.add(&signal, tell);
    }
}

impl Signals {
    pub(crate) fn new(
        path: PathBuf,
        source: String,
        recording: Arc<dyn RecordingSource>,
        chains: Arc<ProcessedChains>,
    ) -> Self {
        Self {
            path,
            source,
            recording,
            chains,
            stored: OnceLock::new(),
            overview: Arc::default(),
            looked_at: AtomicU64::new(NOWHERE),
            made: Mutex::default(),
        }
    }

    /// The source's id.
    pub(crate) fn source(&self) -> &str {
        &self.source
    }

    pub(crate) fn info(&self) -> &RecordingInfo {
        self.recording.info()
    }

    /// As stored, with its overview.
    pub(crate) fn stored(&self) -> Reply<&Arc<LocalSignal>> {
        let open = || {
            let named = Some((self.path.as_path(), self.source.as_str()));
            LocalSignal::open(self.recording.clone(), named).map(Arc::new).map_err(|e| e.to_string())
        };
        self.stored.get_or_init(open).as_ref().map_err(|e| RuntimeError::Io(e.clone()))
    }

    /// `block` of the stored signal, read until `cancel` says stop.
    pub(crate) fn read_stored(&self, block: &View, cancel: &Cancel) -> Reply<Envelope> {
        let stored = self.stored()?;
        let source = Until { source: self.recording.as_ref(), stop: cancel.flag() };
        let read = block.read(&source, Some(stored.pyramid().as_ref()));
        still_wanted(cancel)?;
        read.map_err(failed)
    }

    /// The overview is built from `focus` on; without one, from the middle of `block` when that is
    /// a part of the recording (one of most of it moves nothing), and from the start when nobody
    /// looked anywhere yet.
    pub(crate) fn look_at(&self, focus: Option<u64>, block: &View) -> Reply<()> {
        let part = block.samples() * 2 < self.info().samples;
        match focus.or_else(|| part.then(|| block.start + block.samples() / 2)) {
            Some(sample) => {
                self.looked_at.store(sample, Ordering::Relaxed);
                self.stored()?.focus(sample);
            }
            None if self.looked_at.load(Ordering::Relaxed) == NOWHERE => {
                self.looked_at.store(0, Ordering::Relaxed);
                self.stored()?.focus(0);
            }
            None => {}
        }
        Ok(())
    }

    pub(crate) fn watch_stored(&self, tell: TellOverview) -> Reply<()> {
        let signal: Arc<dyn SignalBackend> = self.stored()?.clone();
        self.overview.add(&signal, tell);
        if self.looked_at.load(Ordering::Relaxed) == NOWHERE {
            self.looked_at.store(0, Ordering::Relaxed);
            signal.focus(0);
        }
        Ok(())
    }

    /// The signal through `processing`: kept from an earlier view, or made now (seconds, when a
    /// whitening is fitted), on the device in use or, with `on_cpu`, by a caller that set the CPU.
    pub(crate) fn processed(&self, processing: &Processing, on_cpu: bool) -> Reply<Arc<Made>> {
        self.check(processing)?;
        let channels: Vec<usize> = processing.rows.iter().map(|&row| row as usize).collect();
        let slot = self.slot(processing, on_cpu);
        let made = slot.get_or_init(|| {
            let ops: Vec<String> = processing.nodes.iter().map(|node| node.to_string()).collect();
            let raw: Arc<dyn SignalBackend> = self.stored().map_err(|e| e.to_string())?.clone();
            let signal = self.chains.make(raw, self.recording.clone(), &channels, &ops)?;
            Ok(Arc::new(Made { signal, turns: Arc::default(), overview: Arc::default() }))
        });
        match made {
            Ok(made) => Ok(made.clone()),
            Err(why) => {
                // Not kept: the next view of this chain tries again
                self.made().chains.retain(|(_, kept)| !Arc::ptr_eq(kept, &slot));
                Err(RuntimeError::Invalid(why.clone()))
            }
        }
    }

    /// The signal through `ops` (nodes as JSON) over every channel, for whoever reads it whole.
    pub(crate) fn with_ops(&self, ops: &[String]) -> Reply<Arc<ProcessedSignal>> {
        let raw: Arc<dyn SignalBackend> = self.stored()?.clone();
        self.chains.make(raw, self.recording.clone(), &[], ops).map_err(RuntimeError::Invalid)
    }

    fn check(&self, processing: &Processing) -> Reply<()> {
        let count = self.info().channel_count();
        match processing.rows.iter().find(|&&row| row as usize >= count) {
            Some(row) => Err(RuntimeError::Invalid(format!("no channel {row}: the recording has {count}"))),
            None => Ok(()),
        }
    }

    fn slot(&self, processing: &Processing, on_cpu: bool) -> Arc<Slot> {
        let mut kept = self.made();
        if kept.on_cpu != on_cpu {
            // The same steps on the other device are another object
            kept.on_cpu = on_cpu;
            kept.chains.clear();
            self.chains.clear();
        }
        let slot = match kept.chains.iter().position(|(p, _)| p == processing) {
            Some(at) => kept.chains.remove(at).1,
            None => Arc::default(),
        };
        if kept.chains.len() >= KEPT {
            kept.chains.remove(0);
        }
        kept.chains.push((processing.clone(), slot.clone()));
        slot
    }

    /// Lets go of what the chains hold on the GPU: a sort takes it.
    pub(crate) fn release(&self) {
        let mut kept = self.made();
        if !kept.on_cpu {
            kept.chains.clear();
        }
        self.chains.clear();
    }

    fn made(&self) -> MutexGuard<'_, Kept> {
        self.made.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// A recording that is read until `stop` is set: a view reads it in pieces, and ends at the next.
struct Until<'a> {
    source: &'a dyn RecordingSource,
    stop: &'a AtomicBool,
}

impl Until<'_> {
    fn go_on(&self) -> DspResult<()> {
        if self.stop.load(Ordering::Relaxed) { Err(DspError::Io(cancelled().to_string())) } else { Ok(()) }
    }
}

impl RecordingSource for Until<'_> {
    fn info(&self) -> &RecordingInfo {
        self.source.info()
    }

    fn read(&self, channels: &[usize], samples: Range<u64>, out: &mut [f32]) -> DspResult<()> {
        self.go_on()?;
        self.source.read(channels, samples, out)
    }

    fn read_stored(&self, channels: &[usize], samples: Range<u64>, out: &mut [u8]) -> DspResult<()> {
        self.go_on()?;
        self.source.read_stored(channels, samples, out)
    }

    fn read_stored_frames(&self, samples: Range<u64>, out: &mut [u8]) -> DspResult<bool> {
        self.go_on()?;
        self.source.read_stored_frames(samples, out)
    }

    fn read_native(&self, samples: Range<u64>, out: &mut [f32]) -> DspResult<MemoryOrder> {
        self.go_on()?;
        self.source.read_native(samples, out)
    }

    fn chunk_samples(&self) -> Option<u64> {
        self.source.chunk_samples()
    }

    fn uncompressed(&self) -> bool {
        self.source.uncompressed()
    }
}
