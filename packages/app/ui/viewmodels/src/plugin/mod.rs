//! What a domain plugin adds to the core app (electrophysiology: `dspk-app-synapse`). The core
//! works on any multichannel signal; a plugin brings its domain:
//!
//! | Extension | The core asks | e.g. electrophysiology |
//! |---|---|---|
//! | [`SourceOpener`] | open this file (before dspk-io's generic formats) | SpikeGLX, NWB, with probes |
//! | [`ChannelLayout`] | how channels group, what to call them | shanks, site positions |
//! | [`Sources::synthetic`] | a recording made up on demand | drifting units, noise, hum |
//! | [`AppPlugin::trace_overlay`] | what to draw over the traces of a window | spikes coloured by unit |
//! | [`AppPlugin::workspace`] | the body of a workspace tab | Sorting |
//! | [`Sources::recording_epochs`] | the epochs a recording file holds | NWB `/intervals` (epochs, trials) |
//! | [`AppPlugin::aligned`] | what to show in Analysis around a set of events | units: raster and PETH |
//! | [`AppPlugin::timeline_section`], [`AppPlugin::timeline_add`] | a section of Explore's Timeline panel and its `+` entries | the linked sorting |
//! | per-view data in the session document | `views[i].plugins.<id>` (any JSON) | the linked `.sorting.zarr` |
//!
//! Plugins are compiled in (Rust has no stable plugin ABI): the `dspk-app` binary registers the
//! ones it is built with ([`register`]) before the app starts. Programs under another licence
//! (the GPL sorters) stay separate processes a plugin runs; they are never linked.

use std::ops::Range;
use std::sync::{Arc, OnceLock};

use gpui_kit::{AnyElement, AnyView, App, Entity, Window};

pub use dspk_app_runtime::sources::{
    ChannelGroup, ChannelLayout, SourceOpener, Sources, layout, makes_synthetic, open, open_source, sources, synthetic,
};

use crate::data::store::Store;
use crate::navigation::route::Workspace;
use crate::ui::plot::canvas::Pixel;
use dspk_session::session::ViewDoc;

/// What a view's data holds beyond its continuous signal (traces and heatmaps need only the
/// signal): spike times (the Spikes layer) and units (the Raster layer).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Layers {
    pub spikes: bool,
    pub units: bool,
}

impl Layers {
    fn or(self, other: Layers) -> Layers {
        Layers { spikes: self.spikes || other.spikes, units: self.units || other.units }
    }
}

/// What the installed plugins can draw for session view `view`, together.
pub fn layers(store: &Store, view: &ViewDoc, cx: &App) -> Layers {
    plugins().iter().fold(Layers::default(), |acc, p| acc.or(p.layers(store, view, cx)))
}

/// What to draw over a window of traces: per unit its colour and channels, and marks (spans of
/// session time) of those units. With `dim`, the traces themselves are drawn faint so the marks
/// stand out.
#[derive(Debug, Clone, Default)]
pub struct TraceOverlay {
    pub dim: bool,
    pub units: Vec<OverlayUnit>,
    pub marks: Vec<OverlayMark>,
}

#[derive(Debug, Clone)]
pub struct OverlayUnit {
    pub color: Pixel,
    /// Channels the unit's marks cover, sorted.
    pub channels: Vec<usize>,
}

#[derive(Debug, Clone, Copy)]
pub struct OverlayMark {
    /// Session seconds.
    pub start_sec: f64,
    pub end_sec: f64,
    /// Index into [`TraceOverlay::units`].
    pub unit: u32,
}

/// Spike rows for a raster view: per unit its colour, label and spike times (session seconds)
/// in the window.
#[derive(Debug, Clone, Default)]
pub struct Raster {
    pub rows: Vec<RasterRow>,
}

#[derive(Debug, Clone)]
pub struct RasterRow {
    pub color: Pixel,
    pub label: String,
    pub times: Vec<f64>,
}

/// A domain plugin. Every method has a default: a plugin implements what it adds.
pub trait AppPlugin: Sources + 'static {
    /// Its key in the session document (`views[i].plugins.<id>`) and in logs.
    fn id(&self) -> &'static str;
    fn name(&self) -> &'static str;

    /// A section of Explore's Timeline panel, under its own (title in capitals, as theirs): what
    /// the plugin adds to the session's time (a sorting, for electrophysiology).
    fn timeline_section(
        &self,
        _store: &Entity<Store>,
        _window: &mut Window,
        _cx: &mut App,
    ) -> Option<(&'static str, AnyElement)> {
        None
    }

    /// An action on an entry of a server's file list (File → Open from server) of `kind`, besides
    /// opening recordings: its button's label and what it does with the entry's path.
    fn server_entry(&self, _kind: crate::data::remote::wire::FileKind) -> Option<(&'static str, ServerEntryAction)> {
        None
    }

    /// Entries of the Timeline panel's `+` menu, after the app's own ("Sorting…").
    fn timeline_add(&self) -> Vec<(&'static str, TimelineAdd)> {
        Vec::new()
    }

    /// Called once the store exists (subscribe to its events, create the plugin's state).
    fn install(&self, _store: &Entity<Store>, _cx: &mut App) {}

    /// Marks over the traces of session view `view` for the session-time window `window_sec`.
    fn trace_overlay(
        &self,
        _store: &Store,
        _view: &ViewDoc,
        _window_sec: Range<f64>,
        _cx: &App,
    ) -> Option<TraceOverlay> {
        None
    }

    /// Raster rows of session view `view` for the session-time window `window_sec`.
    fn raster(&self, _store: &Store, _view: &ViewDoc, _window_sec: Range<f64>, _cx: &App) -> Option<Raster> {
        None
    }

    /// What this plugin can draw for session view `view` (e.g. a linked sorting: spikes, units).
    fn layers(&self, _store: &Store, _view: &ViewDoc, _cx: &App) -> Layers {
        Layers::default()
    }

    /// What it shows in Analysis aligned to events `events_s` (seconds of the open recording),
    /// `pre_ms` before to `post_ms` after each (electrophysiology: each unit's raster and PETH).
    fn aligned(
        &self,
        _store: &Entity<Store>,
        _events_s: &[f64],
        _pre_ms: f64,
        _post_ms: f64,
        _window: &mut Window,
        _cx: &mut App,
    ) -> Option<AnyElement> {
        None
    }

    /// The body of workspace `ws` when this plugin provides it.
    fn workspace(
        &self,
        _ws: Workspace,
        _store: &Entity<Store>,
        _window: &mut Window,
        _cx: &mut App,
    ) -> Option<AnyView> {
        None
    }

    /// Its controls in workspace `ws`'s menu row, after the menus (a mode switch, what it shows).
    fn menu_bar(&self, _ws: Workspace, _store: &Entity<Store>, _window: &mut Window, _cx: &mut App) -> Option<AnyView> {
        None
    }

    /// Undo (`redo`: Redo) pressed in workspace `ws`: `true` when what is shown there has edits of
    /// its own and took it (a sorting being curated), so the project's stay as they are.
    fn undo(&self, _ws: Workspace, _store: &Entity<Store>, _redo: bool, _cx: &mut App) -> bool {
        false
    }

    /// Its documents in Code, view only and current (named under one folder of its own, e.g.
    /// `runs/`): (that folder, the documents). Asked again when the session changes.
    fn code_documents(
        &self,
        _store: &gpui_kit::Entity<crate::data::store::Store>,
        _cx: &gpui_kit::App,
    ) -> Option<(&'static str, Vec<(gpui_kit::SharedString, String)>)> {
        None
    }

    /// Its tables for code (Code's Console: there by name), as (title, table, version: another
    /// version is written anew). Asked when a cell runs.
    fn console_tables(
        &self,
        _store: &gpui_kit::Entity<crate::data::store::Store>,
        _cx: &gpui_kit::App,
    ) -> Vec<(String, std::sync::Arc<kitchen_dataframe::Table>, String)> {
        Vec::new()
    }

    /// Its pages in the Programs window (what it installs beside the app: sorter programs…).
    fn programs(&self) -> Vec<kitchen_shell::ProgramsPage> {
        Vec::new()
    }

    /// Whether this plugin provides workspace `ws` (its tab is shown).
    fn provides(&self, _ws: Workspace) -> bool {
        false
    }
}

static PLUGINS: OnceLock<Vec<Arc<dyn AppPlugin>>> = OnceLock::new();

/// Registers the plugins the app is built with (once, before it starts).
pub fn register(plugins: Vec<Arc<dyn AppPlugin>>) {
    dspk_app_runtime::sources::register(plugins.iter().map(|p| p.clone() as Arc<dyn Sources>).collect());
    if PLUGINS.set(plugins).is_err() {
        tracing::warn!("plugins are registered once");
    }
}

/// The registered plugins (none when [`register`] was not called: tests, a core-only build).
pub fn plugins() -> &'static [Arc<dyn AppPlugin>] {
    PLUGINS.get().map_or(&[], Vec::as_slice)
}

/// Undo (`redo`: Redo) of what is shown: a plugin's document, else the project's session.
pub fn undo(store: &Entity<Store>, redo: bool, cx: &mut App) {
    let shown = store.read(cx).workspace;
    if !plugins().iter().any(|plugin| plugin.undo(shown, store, redo, cx)) {
        store.update(cx, |store, cx| store.undo(redo, cx));
    }
}

/// What a plugin does with an entry of a server's file list: the store, the entry's path under the
/// server's data root.
pub type ServerEntryAction = std::rc::Rc<dyn Fn(&Entity<Store>, String, &mut Window, &mut App)>;

/// Every plugin's action on a server entry of `kind`.
pub fn server_entry_actions(kind: crate::data::remote::wire::FileKind) -> Vec<(&'static str, ServerEntryAction)> {
    plugins().iter().filter_map(|p| p.server_entry(kind)).collect()
}

/// What a plugin's entry of the Timeline panel's `+` menu does.
pub type TimelineAdd = std::rc::Rc<dyn Fn(&Entity<Store>, &mut Window, &mut App)>;

/// Every plugin's section of the Timeline panel.
pub fn timeline_sections(store: &Entity<Store>, window: &mut Window, cx: &mut App) -> Vec<(&'static str, AnyElement)> {
    plugins().iter().filter_map(|p| p.timeline_section(store, window, cx)).collect()
}

/// Every plugin's entries of the Timeline panel's `+` menu.
pub fn timeline_adds() -> Vec<(&'static str, TimelineAdd)> {
    plugins().iter().flat_map(|p| p.timeline_add()).collect()
}
