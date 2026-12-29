//! Where recordings come from: the generic formats of dspk-io, and the openers and synthetic
//! recordings the app's plugins register (electrophysiology: SpikeGLX, NWB, probes). Every plugin
//! is a [`Sources`]; the desktop app registers them before it starts.

use std::path::Path;
use std::sync::{Arc, OnceLock};

use dspk::io::SourceEntry;
use dspk_ops::base::{DspResult, RecordingSource};

/// Channels in groups (e.g. the shanks of a probe) and a label per channel (e.g. its site).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ChannelLayout {
    /// What a group is called in lists (`Shank`).
    pub group_kind: String,
    pub groups: Vec<ChannelGroup>,
    /// Per channel (index = channel), shown next to it.
    pub labels: Vec<Option<String>>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ChannelGroup {
    pub name: String,
    /// Channels in display order.
    pub channels: Vec<usize>,
}

impl ChannelLayout {
    pub fn label(&self, channel: usize) -> Option<&str> {
        self.labels.get(channel)?.as_deref()
    }
}

/// Opens the files of a domain's formats.
pub trait SourceOpener: Send + Sync {
    /// Whether `path` is one of its formats (cheap: the name or a header).
    fn reads(&self, path: &Path) -> bool;
    fn sources(&self, path: &Path) -> DspResult<Vec<SourceEntry>>;
    fn open(&self, path: &Path, id: &str) -> DspResult<Box<dyn RecordingSource>>;
    /// The channel layout of source `id` of `path`, when the file stores one.
    fn layout(&self, _path: &Path, _id: &str) -> Option<ChannelLayout> {
        None
    }
}

/// What a plugin adds to where recordings come from. Every method has a default.
pub trait Sources: Send + Sync {
    fn opener(&self) -> Option<&dyn SourceOpener> {
        None
    }

    /// Whether [`Self::synthetic`] makes recordings (the File menu offers one only then).
    fn makes_synthetic(&self) -> bool {
        false
    }

    /// A recording computed on demand (`channels` × `duration_sec` at `sample_rate`).
    fn synthetic(
        &self,
        _channels: usize,
        _sample_rate: f64,
        _duration_sec: f64,
    ) -> Option<anyhow::Result<Arc<dyn RecordingSource>>> {
        None
    }

    /// Epochs the recording file at `path` holds itself (electrophysiology: NWB's `/intervals`
    /// tables), in seconds from the recording's start, which is `start_sec` of the session.
    fn recording_epochs(&self, _path: &Path, _start_sec: f64) -> Vec<dspk_session::epoch::EpochDoc> {
        Vec::new()
    }
}

static PROVIDERS: OnceLock<Vec<Arc<dyn Sources>>> = OnceLock::new();

/// Registers what the plugins add (once, before the app starts).
pub fn register(providers: Vec<Arc<dyn Sources>>) {
    if PROVIDERS.set(providers).is_err() {
        tracing::warn!("sources are registered once");
    }
}

/// The registered providers (none when [`register`] was not called: tests, a core-only build).
pub fn providers() -> &'static [Arc<dyn Sources>] {
    PROVIDERS.get().map_or(&[], Vec::as_slice)
}

/// The epochs the recording file at `path` holds, from every provider.
pub fn recording_epochs(path: &Path, start_sec: f64) -> Vec<dspk_session::epoch::EpochDoc> {
    providers().iter().flat_map(|p| p.recording_epochs(path, start_sec)).collect()
}

/// `path`'s sources: the first plugin that reads the file, else dspk-io's generic formats.
pub fn sources(path: &Path) -> DspResult<Vec<SourceEntry>> {
    match opener_of(path) {
        Some(o) => o.sources(path),
        None => dspk::io::sources(path),
    }
}

/// The plugin opener that reads `path`, if any.
fn opener_of(path: &Path) -> Option<&'static dyn SourceOpener> {
    providers().iter().filter_map(|p| p.opener()).find(|o| o.reads(path))
}

/// Source `id` of `path`, by the opener that listed it.
pub fn open_source(path: &Path, id: &str) -> DspResult<Box<dyn RecordingSource>> {
    match opener_of(path) {
        Some(o) => o.open(path, id),
        None => dspk::io::open_source(path, id),
    }
}

/// Source `id` of `path` (`None`: the file's default source).
pub fn open(path: &Path, id: Option<&str>) -> DspResult<Box<dyn RecordingSource>> {
    match id {
        Some(id) => open_source(path, id),
        None => {
            let list = sources(path)?;
            let id = dspk::io::default_source(&list).map(|e| e.id.clone()).unwrap_or_default();
            open_source(path, &id)
        }
    }
}

/// The channel layout of source `id` of `path`, from the opener that reads it.
pub fn layout(path: &Path, id: &str) -> Option<ChannelLayout> {
    opener_of(path)?.layout(path, id)
}

/// Whether a provider makes synthetic recordings (none in a browser build without dspk-synapse).
pub fn makes_synthetic() -> bool {
    providers().iter().any(|p| p.makes_synthetic())
}

/// A synthetic recording from the first provider that makes one.
pub fn synthetic(
    channels: usize,
    sample_rate: f64,
    duration_sec: f64,
) -> Option<anyhow::Result<Arc<dyn RecordingSource>>> {
    providers().iter().find_map(|p| p.synthetic(channels, sample_rate, duration_sec))
}
