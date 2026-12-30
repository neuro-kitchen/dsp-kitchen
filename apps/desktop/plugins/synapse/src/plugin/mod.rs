//! The plugin as the app sees it: what it adds to Explore (the spike overlay, the raster, the
//! timeline's sortings), the Spike sorting workspace, Analysis's aligned units,
//! and the server's sortings.

use std::ops::Range;

use dspk_app_api::data::store::Store;
use dspk_app_api::navigation::route::Workspace;
use dspk_app_api::plugin::{AppPlugin, Layers, Raster, TraceOverlay};
use dspk_session::session::ViewDoc;
use gpui_kit::{AnyElement, AnyView, App, AppContext as _, Entity, Window};

use crate::sorting::Snippets;
use crate::spikes::{Mode, SpikesWorkspace, mode};
use crate::state::SynapseState;
use crate::{ID, aligned, opener};

mod overlays;
mod sources;

pub struct SynapsePlugin {
    opener: opener::SynapseOpener,
    /// Analysis: the last units-aligned-to-events cards.
    aligned: aligned::Cache,
}

impl SynapsePlugin {
    pub fn new() -> Self {
        Self { opener: opener::SynapseOpener, aligned: aligned::Cache::default() }
    }
}

impl Default for SynapsePlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl AppPlugin for SynapsePlugin {
    fn id(&self) -> &'static str {
        ID
    }

    fn name(&self) -> &'static str {
        "Electrophysiology"
    }

    fn install(&self, store: &Entity<Store>, cx: &mut App) {
        let state = cx.new(|cx| SynapseState::new(store.clone(), cx));
        // Closing the app asks about curation not saved yet
        let unsaved = state.downgrade();
        kitchen_shell::closing::register(cx, move |cx| crate::state::unsaved_curations(&unsaved, cx));
        crate::state::install(state, cx);
        // The units selected are the same in Curate and in the side panels
        #[cfg(not(target_family = "wasm"))]
        crate::spikes::curate::shared::define(cx);
        // Curation's keys join keybindings.toml (its defaults are written with the app's)
        let _ = crate::spikes::curate::curation_keys();
        // The device and its PCA kernels get ready while the user opens a recording, so the
        // first unit clicked in Curation does not wait for them (seconds, cold)
        cx.background_spawn(async {
            let snippets = Snippets {
                channel: 0,
                before: 2,
                after: 2,
                rows: (0..8).map(|k| (None, k as u64, vec![k as f32, 1.0, -(k as f32), 0.5])).collect(),
            };
            let _ = snippets.pca2();
        })
        .detach();
    }

    /// In Curate, the curation's own edits, also when there is none left to take back.
    fn undo(&self, ws: Workspace, store: &Entity<Store>, redo: bool, cx: &mut App) -> bool {
        if ws != Workspace::Sorting || mode::shown(store, cx) != Mode::Curate {
            return false;
        }
        let Some(state) = crate::state(cx) else { return false };
        let Some(path) = state.read(cx).active_sorting_path(cx) else { return false };
        state.update(cx, |s, cx| s.undo(&path, redo, cx));
        true
    }

    /// The active view's sorting over `source`: every spike near the window, on its unit's
    /// extent channels, over its template's samples; the traces faint.
    fn trace_overlay(&self, store: &Store, view: &ViewDoc, window_sec: Range<f64>, cx: &App) -> Option<TraceOverlay> {
        overlays::trace_overlay(store, view, window_sec, cx)
    }

    fn layers(&self, store: &Store, view: &ViewDoc, cx: &App) -> Layers {
        overlays::layers(store, view, cx)
    }

    fn raster(&self, store: &Store, view: &ViewDoc, window_sec: Range<f64>, cx: &App) -> Option<Raster> {
        overlays::raster(store, view, window_sec, cx)
    }

    fn provides(&self, ws: Workspace) -> bool {
        ws == Workspace::Sorting
    }

    fn workspace(&self, ws: Workspace, store: &Entity<Store>, window: &mut Window, cx: &mut App) -> Option<AnyView> {
        (ws == Workspace::Sorting).then(|| cx.new(|cx| SpikesWorkspace::new(store.clone(), window, cx)).into())
    }

    fn menu_bar(&self, ws: Workspace, store: &Entity<Store>, _: &mut Window, cx: &mut App) -> Option<AnyView> {
        (ws == Workspace::Sorting).then(|| cx.new(|cx| crate::spikes::header::SpikesBar::new(store.clone(), cx)).into())
    }

    /// The open recording's runs' parameters (dspk-run.json), one document each.
    fn code_documents(
        &self,
        store: &gpui_kit::Entity<dspk_app_api::data::store::Store>,
        cx: &gpui_kit::App,
    ) -> Option<(&'static str, Vec<(gpui_kit::SharedString, String)>)> {
        let docs = crate::spikes::runs::runs(store, cx)
            .into_iter()
            .filter_map(|r| {
                let text = r.file?.record?.to_string();
                Some((format!("runs/{}.json", r.name).into(), text))
            })
            .collect();
        Some(("runs/", docs))
    }

    /// The shown sorting's units and channels, by name (`units`, `channels`).
    fn console_tables(
        &self,
        _store: &gpui_kit::Entity<dspk_app_api::data::store::Store>,
        cx: &gpui_kit::App,
    ) -> Vec<(String, std::sync::Arc<kitchen_dataframe::Table>, String)> {
        let Some(st) = crate::state(cx) else { return Vec::new() };
        let (Some(path), Some(sorting)) = (st.read(cx).active_sorting_path(cx), st.read(cx).active_sorting(cx)) else {
            return Vec::new();
        };
        let version = format!("{}#{:p}", path.display(), std::sync::Arc::as_ptr(&sorting));
        vec![
            ("units".into(), std::sync::Arc::new(crate::table::units(&sorting).0.to_table()), version.clone()),
            ("channels".into(), std::sync::Arc::new(crate::table::channels(&sorting).0.to_table()), version),
        ]
    }

    fn programs(&self) -> Vec<kitchen_shell::ProgramsPage> {
        vec![crate::programs::page()]
    }

    fn aligned(
        &self,
        store: &Entity<Store>,
        events_s: &[f64],
        pre_ms: f64,
        post_ms: f64,
        _: &mut Window,
        cx: &mut App,
    ) -> Option<AnyElement> {
        aligned::section(&self.aligned, store, events_s, pre_ms, post_ms, cx)
    }

    fn timeline_section(
        &self,
        store: &Entity<Store>,
        _window: &mut Window,
        cx: &mut App,
    ) -> Option<(&'static str, AnyElement)> {
        Some(("SORTINGS", crate::explore_section::timeline_section(store, cx)))
    }

    fn timeline_add(&self) -> Vec<(&'static str, dspk_app_api::plugin::TimelineAdd)> {
        vec![(
            "Sorting…",
            std::rc::Rc::new(|store: &Entity<Store>, window: &mut Window, cx: &mut App| {
                match store.read(cx).active_view().map(|v| v.id.clone()) {
                    // A page served by a server: its sortings are the server's (Curate on one)
                    Some(_) if dspk_app_api::platform::remote::served() => {
                        store.update(cx, |s, cx| s.set_status("Pick a sorting on the server: Curate", cx));
                        dspk_app_api::commands::run_command("file.open_server", window, cx);
                    }
                    Some(view) => crate::explore_section::pick_and_attach(store, view, cx),
                    None => {
                        store.update(cx, |s, cx| s.set_status("Open a recording first: a sorting belongs to one", cx))
                    }
                }
            }),
        )]
    }

    fn server_entry(
        &self,
        kind: dspk_app_api::data::remote::wire::FileKind,
    ) -> Option<(&'static str, dspk_app_api::plugin::ServerEntryAction)> {
        (kind == dspk_app_api::data::remote::wire::FileKind::Sorting).then(|| {
            let action: dspk_app_api::plugin::ServerEntryAction =
                std::rc::Rc::new(|store: &Entity<Store>, path: String, _: &mut Window, cx: &mut App| {
                    crate::explore_section::open_server_sorting(store, path, cx)
                });
            ("Curate", action)
        })
    }
}
