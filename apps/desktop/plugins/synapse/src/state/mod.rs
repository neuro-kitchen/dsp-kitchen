//! The plugin's state, one per app: the sortings open and how their curation is (the curation itself
//! is a document of the project's core), the units followed, the Sort choices, and the Spike sorting
//! workspace's mode.
//!
//! - [`runs`]: the open recording's runs on disk, read off the UI thread
//! - [`load`]: reading a sorting (from disk, a page's files, or the page's server)
//! - [`desk`]: the runtime a curation is a document of
//! - [`curation`]: the calls that change it: curate, undo, redo, save, discard
//! - [`following`]: what is heard of its changes, and what is drawn then
//! - [`replay`]: the unsaved edits of a document that went, made again or kept aside
//! - [`on_server`]: what a page asks its server to read of a recording
//! - [`visibility`]: the units a mode follows, marked on the traces

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use dspk_app_api::data::store::{AppEvent, Store};
use dspk_electrophysiology::curation::alone::Alone;
use dspk_electrophysiology::curation::open::Curations;
use gpui_kit::{App, Context, Entity, EventEmitter, Global, Subscription, Task};

use crate::sorting::SortingData;
use crate::sorting_of;
use crate::spikes::Mode;
use crate::spikes::runs::RunFiles;

mod curation;
mod desk;
mod following;
mod load;
mod on_server;
mod replay;
mod runs;
mod sorters;
#[cfg(all(test, not(target_family = "wasm")))]
pub(crate) mod tests;
mod visibility;

pub use curation::CurationNow;
pub(crate) use curation::unsaved_curations;
pub use on_server::OnServer;

use following::OpenSorting;

/// The plugin's state: the open sortings and their curation, the Sort choices.
pub struct SynapseState {
    pub store: Entity<Store>,
    /// The sortings open here, each with where its curation is.
    open: HashMap<PathBuf, OpenSorting>,
    /// The curations as they are now: what is drawn comes from there.
    curations: Curations,
    /// The runtime of sortings no core can have.
    alone: Arc<Alone>,
    loading: HashSet<PathBuf>,
    /// The logs whose edits could not be made again, by sorting, the oldest first.
    kept: HashMap<PathBuf, Vec<replay::Kept>>,
    /// Units a mode is focused on (Sort, Curate): its strip marks only those.
    pub focus: HashMap<Mode, Vec<usize>>,
    /// The Spike sorting workspace's mode, and the one last used per recording.
    pub mode: Mode,
    modes: HashMap<PathBuf, Mode>,
    /// What the sorter programs run (none: being asked), and whether they are being installed.
    pub sorters: Option<Result<dspk_electrophysiology::sorting::describe::Described, String>>,
    pub installing: bool,
    /// A sorting opened before its recording: (recording, sorting), shown once the recording
    /// is the open one.
    pub opening_with: Option<(PathBuf, PathBuf)>,
    /// Each sorter program's check against its release (none in the map: not checked; `None`:
    /// checking).
    pub checks: std::collections::HashMap<&'static str, Option<Result<bool, String>>>,
    /// Index into [`dspk_electrophysiology::sorting::request::PROBES`].
    pub probe: usize,
    /// The runs on disk as last read, what was looked for then, and the read under way.
    run_files: RunFiles,
    runs_asked: runs::Asked,
    _runs: Option<Task<()>>,
    /// Sorting opened directly in Curation without an open recording / active view.
    pub standalone_sorting: Option<PathBuf>,
    _store: Subscription,
}

/// What changed in the plugin's state.
pub enum SynapseEvent {
    SortingLoaded(PathBuf),
    /// What the sorter programs run changed (asked again, installing, installed).
    SortersChanged,
    /// The runs on disk changed (made, deleted, a record or a curation saved).
    RunsChanged,
    /// The Spike sorting workspace's mode changed.
    ModeChanged,
    /// The curation of a sorting changed (labels, merges, undo, a save), whoever changed it.
    Curated(PathBuf),
}

impl EventEmitter<SynapseEvent> for SynapseState {}

struct Synapse(Entity<SynapseState>);
impl Global for Synapse {}

/// Makes `state` the plugin's (once, when the plugin is installed).
pub(crate) fn install(state: Entity<SynapseState>, cx: &mut App) {
    cx.set_global(Synapse(state));
}

/// The plugin's state (once installed).
pub fn state(cx: &App) -> Option<Entity<SynapseState>> {
    cx.try_global::<Synapse>().map(|s| s.0.clone())
}

impl SynapseState {
    pub(crate) fn new(store: Entity<Store>, cx: &mut Context<Self>) -> Self {
        let sub = cx.subscribe(&store, |this, _, e: &AppEvent, cx| {
            if matches!(e, AppEvent::Document(_) | AppEvent::RecordingChanged) {
                this.load_active(cx);
            }
            if matches!(e, AppEvent::RecordingChanged) {
                this.recording_changed(cx);
                this.close_unused(cx);
            }
            if matches!(e, AppEvent::Document(_) | AppEvent::RecordingChanged) {
                this.show_waiting_sorting(cx);
            }
            this.follow_runs(e, cx);
        });
        let curations = desk::curations();
        let mut this = Self {
            store,
            open: HashMap::new(),
            alone: Arc::new(Alone::new(&curations)),
            curations,
            loading: HashSet::new(),
            kept: HashMap::new(),
            focus: HashMap::new(),
            mode: Mode::Sort,
            modes: HashMap::new(),
            sorters: None,
            installing: false,
            opening_with: None,
            checks: Default::default(),
            probe: 0,
            run_files: RunFiles::default(),
            runs_asked: Default::default(),
            _runs: None,
            standalone_sorting: None,
            _store: sub,
        };
        this.load_active(cx);
        this.refresh_runs(cx);
        this.describe_sorters(cx);
        this
    }

    /// Path of the active view's linked sorting, or a standalone sorting opened without a recording.
    pub fn active_sorting_path(&self, cx: &App) -> Option<PathBuf> {
        self.store.read(cx).active_view().and_then(sorting_of).or_else(|| self.standalone_sorting.clone())
    }

    /// The active view's sorting (curated), loaded once.
    pub fn active_sorting(&self, cx: &App) -> Option<Arc<SortingData>> {
        let path = self.active_sorting_path(cx)?;
        self.sorting(&path)
    }

    /// Shows the sorting opened before its recording, once that recording is the open one.
    fn show_waiting_sorting(&mut self, cx: &mut Context<Self>) {
        let Some((rec, _)) = &self.opening_with else { return };
        let open = self.store.read(cx).active_view().is_some_and(|v| &v.recording.path == rec);
        if !open {
            return;
        }
        let Some((_, sorting)) = self.opening_with.take() else { return };
        let store = self.store.clone();
        cx.defer(move |cx| {
            crate::spikes::runs::show(&store, sorting, cx);
            crate::spikes::mode::open_curate(&store, cx);
        });
    }

    /// Opens a sorting on its own (no recording is open yet).
    pub fn set_standalone_sorting(&mut self, path: PathBuf, cx: &mut Context<Self>) {
        self.standalone_sorting = Some(path.clone());
        self.load(path, cx);
        self.refresh_runs(cx);
        cx.notify();
    }

    /// An open sorting as curated.
    pub fn sorting(&self, path: &Path) -> Option<Arc<SortingData>> {
        self.open.get(path).map(|open| open.shown.clone())
    }

    /// Loads the active view's sorting in the background when it is not loaded yet.
    pub fn load_active(&mut self, cx: &mut Context<Self>) {
        if let Some(path) = self.store.read(cx).active_view().and_then(sorting_of) {
            self.load(path, cx);
        }
    }

    /// Shows `mode` in the Spike sorting workspace (remembered for the open recording).
    pub fn set_mode(&mut self, mode: Mode, cx: &mut Context<Self>) {
        if let Some(rec) = self.recording(cx) {
            self.modes.insert(rec, mode);
        }
        if self.mode != mode {
            self.mode = mode;
            self.store.update(cx, |s, cx| s.redraw(cx));
            cx.emit(SynapseEvent::ModeChanged);
            cx.notify();
        }
    }

    /// Another recording: the mode it was left in, else Curate when it has a sorting linked.
    fn recording_changed(&mut self, cx: &mut Context<Self>) {
        let linked = self.store.read(cx).active_view().and_then(sorting_of).is_some();
        let mode = self.recording(cx).and_then(|r| self.modes.get(&r).copied());
        let mode = mode.unwrap_or(if linked { Mode::Curate } else { Mode::Sort });
        if self.mode != mode {
            self.mode = mode;
            cx.emit(SynapseEvent::ModeChanged);
        }
    }

    fn recording(&self, cx: &App) -> Option<PathBuf> {
        self.store.read(cx).recording.as_ref().and_then(|r| r.path.clone())
    }

    /// A Sort choice changed (the panel redraws).
    pub fn choices_changed(&mut self, cx: &mut Context<Self>) {
        self.store.update(cx, |s, cx| s.plugin_changed(cx));
        cx.notify();
    }
}
