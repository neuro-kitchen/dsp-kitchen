//! The curation log of a sorting: edits (by whom, from where), undo and redo, the curated result,
//! saving (beside the sorting, on the page's server, or as a download).

use std::path::PathBuf;
use std::sync::Arc;

use gpui_kit::{App, Context, WeakEntity};
use kitchen_shell::closing::Unsaved;

use super::{SynapseEvent, SynapseState};
use crate::curation::{self, Curation, CurationOp};

/// A curation saved, for Analysis ▸ This session: a short mark of its own (an instant would
/// last on the timeline until the next activity of its lane).
fn saved_activity(file: String) {
    let t = kitchen_shell::activity::now();
    kitchen_shell::activity::record(kitchen_ui::timeline::Activity {
        start: t,
        end: t + 2.0,
        lane: "You".into(),
        kind: "Curation".into(),
        title: "Curation saved".into(),
        assets: vec![file.into()],
        ..Default::default()
    });
}

/// The curations not saved yet, for the question the app asks before it closes.
pub(crate) fn unsaved_curations(state: &WeakEntity<SynapseState>, cx: &App) -> Vec<Unsaved> {
    let Some(state) = state.upgrade() else { return Vec::new() };
    let mut dirty: Vec<_> = state.read(cx).curations.iter().filter(|(_, log)| log.dirty()).collect();
    dirty.sort_by_key(|(path, _)| *path);
    dirty
        .into_iter()
        .map(|(path, _)| {
            let name = path.file_name().unwrap_or(path.as_os_str()).to_string_lossy();
            let (state, path) = (state.clone(), path.clone());
            Unsaved {
                what: format!("the curation of {name}").into(),
                save: std::rc::Rc::new(move |_, cx| state.update(cx, |s, cx| s.save_curation(&path, cx))),
            }
        })
        .collect()
}

impl SynapseState {
    /// The curated sorting of `path` from its log.
    pub(super) fn recurate(&mut self, path: &PathBuf) {
        let (Some(base), Some(log)) = (self.sortings.get(path), self.curations.get(path)) else { return };
        if log.ops.is_empty() {
            self.curated.remove(path);
        } else {
            self.curated.insert(path.clone(), Arc::new(curation::apply(base, &log.ops)));
        }
    }

    pub(super) fn curated_changed(&mut self, path: &PathBuf, cx: &mut Context<Self>) {
        self.recurate(path);
        self.store.update(cx, |s, cx| s.redraw(cx));
        cx.emit(SynapseEvent::Curated(path.clone()));
        cx.notify();
    }

    /// Adds a curation edit to `path`'s log.
    pub fn curate(&mut self, path: &PathBuf, op: CurationOp, cx: &mut Context<Self>) {
        // Where the edit is made: the desktop app, or a page (its server names the client)
        let via = if cfg!(target_family = "wasm") { "page" } else { "desktop" };
        let mut meta = dspk_synapse::curation::EditMeta::now(via);
        // By the person working; a guest is named by the page's server (its client), or "guest"
        meta.by = kitchen_shell::people::current()
            .map(|p| p.name)
            .or_else(|| (!self.served.contains(path)).then(|| kitchen_shell::people::GUEST.to_string()));
        self.curations.entry(path.clone()).or_default().push_with(op, meta);
        self.curated_changed(path, cx);
    }

    pub fn undo(&mut self, path: &PathBuf, cx: &mut Context<Self>) {
        if self.curations.get_mut(path).is_some_and(Curation::undo) {
            self.curated_changed(path, cx);
        }
    }

    pub fn redo(&mut self, path: &PathBuf, cx: &mut Context<Self>) {
        if self.curations.get_mut(path).is_some_and(Curation::redo) {
            self.curated_changed(path, cx);
        }
    }

    /// Writes `path`'s curation log into the store (`dspk-curation.json`).
    pub fn save_curation(&mut self, path: &PathBuf, cx: &mut Context<Self>) {
        // A sorting on the page's server: saved there
        if self.served.contains(path) {
            let Some(log) = self.curations.get(path) else { return };
            let meta = log.file().ops.into_iter().map(|e| e.meta).collect();
            let undone = log.undone.clone();
            let call = dspk_electrophysiology::curation::service::SaveCall {
                path: path.to_string_lossy().into_owned(),
                ops: log.ops.clone(),
                meta,
                undone,
            };
            let (body, path) = (serde_json::to_vec(&call).unwrap_or_default(), path.clone());
            cx.spawn(async move |this, cx| {
                let saved = dspk_app_api::platform::remote::plugin_call(
                    dspk_electrophysiology::curation::service::PLUGIN,
                    "save",
                    body,
                )
                .await;
                let _ = this.update(cx, |s, cx| {
                    let status = match saved {
                        Ok(_) => {
                            let n = s.curations.get_mut(&path).map(|log| {
                                log.saved = log.ops.len();
                                log.ops.len()
                            });
                            saved_activity(format!("{} (on the server)", path.display()));
                            format!("Curation saved on the server: {} ({} edits)", path.display(), n.unwrap_or(0))
                        }
                        Err(e) => format!("Curation not saved: {e:#}"),
                    };
                    s.store.update(cx, |st, cx| st.set_status(status, cx));
                    s.refresh_runs(cx);
                    cx.emit(SynapseEvent::Curated(path.clone()));
                    cx.notify();
                });
            })
            .detach();
            return;
        }
        // A page on its own (the files it picked, read into memory): the log as a download, to
        // put into the .sorting.zarr folder (where the desktop and `dspk` read it)
        if dspk_app_api::platform::remote::runs_alone() {
            let Some(log) = self.curations.get_mut(path) else { return };
            let file = log.file();
            let bytes = serde_json::to_vec_pretty(&file).unwrap_or_default();
            let status = match dspk_app_api::platform::remote::download(
                dspk_synapse::curation::CURATION_FILE,
                &bytes,
                "application/json",
            ) {
                Ok(()) => {
                    log.saved = log.ops.len();
                    format!(
                        "Curation downloaded ({} edits): put {} into {}",
                        log.ops.len(),
                        dspk_synapse::curation::CURATION_FILE,
                        path.display()
                    )
                }
                Err(e) => format!("Curation not downloaded: {e:#}"),
            };
            self.store.update(cx, |s, cx| s.set_status(status, cx));
            cx.emit(SynapseEvent::Curated(path.clone()));
            cx.notify();
            return;
        }
        let Some(log) = self.curations.get_mut(path) else { return };
        let status = match log.save(path) {
            Ok(file) => {
                saved_activity(file.display().to_string());
                format!("Curation saved: {} ({} edits)", dspk_session::paths::short_path(&file), log.ops.len())
            }
            Err(e) => format!("Curation not saved: {e:#}"),
        };
        self.refresh_runs(cx);
        self.store.update(cx, |s, cx| s.set_status(status, cx));
        cx.emit(SynapseEvent::Curated(path.clone()));
        cx.notify();
    }
}
