//! The curation of a sorting as the screens edit it: every edit, undo, redo and save is a call to the
//! runtime its document is open in ([`super::desk`]), one after the other in the order made. The
//! change shows when the runtime tells of it ([`super::following`]), as another client's does.

use std::path::{Path, PathBuf};

use dspk_app_api::platform::remote;
use dspk_electrophysiology::curation::document::CurationEdit;
use dspk_synapse::curation::CURATION_FILE;
use gpui_kit::{App, Context, WeakEntity};
use kitchen_client::{Answer, Caller, Reply, Request, RuntimeError};
use kitchen_shell::closing::Unsaved;
use kitchen_shell::people::{self, GUEST};
use serde_json::Value;

use super::desk::Desk;
use super::{SynapseEvent, SynapseState};
use crate::curation::CurationOp;

/// What follows an answer.
type Done = Box<dyn FnOnce(&mut SynapseState, Reply<Answer>, &mut Context<SynapseState>)>;

/// A call waiting for the ones before it.
pub(super) struct Job {
    caller: Caller,
    /// Of the document with this id: it may be opened again while the call waits.
    request: Box<dyn FnOnce(String) -> Request>,
    done: Done,
}

/// How the curation of a sorting is now.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CurationNow {
    pub edits: usize,
    pub unsaved: bool,
    pub can_undo: bool,
    pub can_redo: bool,
}

/// Who edits: the person working in the app, or a guest.
pub(super) fn caller() -> Caller {
    Caller::new(people::who(), if cfg!(target_family = "wasm") { "page" } else { "app" })
}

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

fn name_of(path: &Path) -> String {
    path.file_name().unwrap_or(path.as_os_str()).to_string_lossy().into_owned()
}

/// The work not saved yet, for the question the app asks before it closes: the curations open here,
/// then the documents another program left in the app's cores (an agent that joined it).
pub(crate) fn unsaved_curations(state: &WeakEntity<SynapseState>, cx: &App) -> Vec<Unsaved> {
    let Some(state) = state.upgrade() else { return Vec::new() };
    let open = &state.read(cx).open;
    let mut dirty: Vec<&PathBuf> = open.iter().filter(|(_, o)| o.info.unsaved).map(|(path, _)| path).collect();
    dirty.sort();
    let mut unsaved: Vec<Unsaved> = dirty
        .into_iter()
        .map(|path| {
            let (state, path) = (state.clone(), path.clone());
            Unsaved {
                what: format!("the curation of {}", name_of(&path)).into(),
                save: std::rc::Rc::new(move |_, cx| state.update(cx, |s, cx| s.save_now(&path, cx))),
            }
        })
        .collect();
    let mut kept: Vec<&PathBuf> = state.read(cx).kept.keys().collect();
    kept.sort();
    unsaved.extend(kept.into_iter().map(|path| {
        let (state, path) = (state.clone(), path.clone());
        Unsaved {
            what: format!("edits of {} that could not be made again (saved as a file)", name_of(&path)).into(),
            save: std::rc::Rc::new(move |_, cx| state.update(cx, |s, cx| s.download_kept(&path, cx))),
        }
    }));
    #[cfg(not(target_family = "wasm"))]
    for core in dspk_app_api::data::core::all() {
        use kitchen_client::{Reach, Runtime as _};
        for doc in core.documents().docs(Reach::Everything) {
            // The app's own session is asked about by the store
            let ours =
                open.values().any(|o| o.info.doc == doc.doc) || state.read(cx).store.read(cx).has_session(&doc.doc);
            if !doc.unsaved || ours {
                continue;
            }
            // By its folder's name: a project's is `.`
            let path = core.documents().path(&doc.doc).unwrap_or_else(|_| PathBuf::from(&doc.path));
            let (core, state, id) = (core.clone(), state.clone(), doc.doc);
            unsaved.push(Unsaved {
                what: format!("the {} of {}, edited by a program that joined", doc.kind, name_of(&path)).into(),
                save: std::rc::Rc::new(move |_, cx| {
                    if let Err(e) = core.local().save_doc(&caller(), &id) {
                        let store = state.read(cx).store.clone();
                        store.update(cx, |s, cx| s.set_status(format!("Not saved: {e}"), cx));
                    }
                }),
            });
        }
    }
    unsaved
}

impl SynapseState {
    /// How the curation of `path` is now; `None`: it is not open.
    pub fn curation(&self, path: &Path) -> Option<CurationNow> {
        let open = self.open.get(path).filter(|o| o.desk.is_some())?;
        let info = &open.info;
        Some(CurationNow {
            edits: open.drawn.as_ref().map_or(0, |d| d.edits().len()),
            unsaved: info.unsaved,
            can_undo: info.can_undo,
            can_redo: info.can_redo,
        })
    }

    /// The edits made to `path`, in order: those the sorting shown has.
    pub fn edits(&self, path: &Path) -> &[CurationOp] {
        self.open.get(path).and_then(|open| open.drawn.as_ref()).map_or(&[], |drawn| drawn.edits())
    }

    pub(super) fn say(&mut self, status: impl Into<String>, cx: &mut Context<Self>) {
        let status = status.into();
        self.store.update(cx, |s, cx| s.set_status(status, cx));
    }

    /// Makes `request` of `path`'s document after the calls already waiting, then `done`.
    fn ask(
        &mut self,
        path: &Path,
        request: impl FnOnce(String) -> Request + 'static,
        done: impl FnOnce(&mut Self, Reply<Answer>, &mut Context<Self>) + 'static,
        cx: &mut Context<Self>,
    ) {
        let Some(open) = self.open.get_mut(path) else { return };
        if open.desk.is_none() {
            return self.say(format!("{}: its curation is not open, so it cannot be edited", name_of(path)), cx);
        }
        open.jobs.push_back(Job { caller: caller(), request: Box::new(request), done: Box::new(done) });
        self.pump(path, cx);
    }

    /// Makes the first waiting call, unless one is under way.
    pub(super) fn pump(&mut self, path: &Path, cx: &mut Context<Self>) {
        let Some(open) = self.open.get_mut(path).filter(|o| !o.busy && !o.reopening) else { return };
        let Some(desk) = open.desk.clone() else { return open.jobs.clear() };
        let Some(Job { caller, request, done }) = open.jobs.pop_front() else { return };
        open.busy = true;
        let request = request(open.info.doc.clone());
        let path = path.to_path_buf();
        cx.spawn(async move |this, cx| {
            let answer = desk.call(&caller, request).await;
            let _ = this.update(cx, |s, cx| {
                if let Some(open) = s.open.get_mut(&path) {
                    open.busy = false;
                }
                s.answered(&path, &answer, cx);
                done(s, answer, cx);
                s.pump(&path, cx);
            });
        })
        .detach();
    }

    /// Where an answer says the document is, which its event may say later.
    fn answered(&mut self, path: &Path, answer: &Reply<Answer>, cx: &mut Context<Self>) {
        let info = match answer {
            Ok(Answer::Doc { state }) => state.info.clone(),
            Ok(Answer::Applied { info, .. }) => info.clone(),
            _ => return,
        };
        self.told(path, info, cx);
    }

    /// Makes `edit` in the curation of `path`; `made` is given the units it made (a merge's or a
    /// split's new unit, those a merge gives back), by id, once it is made. A refusal is said in the
    /// status bar.
    pub fn curate(
        &mut self,
        path: &Path,
        edit: CurationEdit,
        made: impl FnOnce(&mut Self, Vec<usize>, &mut Context<Self>) + 'static,
        cx: &mut Context<Self>,
    ) {
        let edits = match serde_json::to_value(&edit) {
            Ok(edit) => vec![edit],
            Err(e) => return self.say(format!("Not done: {e}"), cx),
        };
        let request = move |doc| Request::DocApply { doc, edits, if_revision: None };
        let done = |s: &mut Self, answer: Reply<Answer>, cx: &mut Context<Self>| match answer {
            Ok(Answer::Applied { made: told, .. }) => made(s, units_made(&told), cx),
            Ok(_) => {}
            Err(e) => s.say(format!("Not done: {e}"), cx),
        };
        self.ask(path, request, done, cx);
    }

    /// Takes the last edit back, whoever made it; with `redo`, puts it again.
    pub fn undo(&mut self, path: &Path, redo: bool, cx: &mut Context<Self>) {
        let done = move |s: &mut Self, answer: Reply<Answer>, cx: &mut Context<Self>| {
            if let Err(e) = answer {
                s.say(format!("Not {}: {e}", if redo { "redone" } else { "undone" }), cx);
            }
        };
        self.ask(path, move |doc| Request::DocUndo { doc, redo }, done, cx);
    }

    /// Writes the curation of `path` where it is kept (`dspk-curation.json` in the sorting, here or
    /// on the page's server); a page on its own gives it as a download.
    pub fn save_curation(&mut self, path: &Path, cx: &mut Context<Self>) {
        let ours = path.to_path_buf();
        if remote::runs_alone() || (remote::served() && !self.on_server(path)) {
            // Once the edits still waiting are made
            self.ask(path, |doc| Request::DocGet { doc }, move |s, _, cx| s.write_out(ours, cx), cx);
        } else {
            let done =
                move |s: &mut Self, answer: Reply<Answer>, cx: &mut Context<Self>| s.saved(&ours, answer, None, cx);
            self.ask(path, |doc| Request::DocSave { doc }, done, cx);
        }
    }

    /// [`Self::save_curation`] that is over when it returns, as the app closes: the calls waiting,
    /// then the save, on this thread.
    pub(super) fn save_now(&mut self, path: &Path, cx: &mut Context<Self>) {
        let Some(open) = self.open.get_mut(path) else { return };
        let Some(Desk::Here(runtime, _)) = open.desk.clone() else { return self.save_curation(path, cx) };
        let doc = open.info.doc.clone();
        for job in std::mem::take(&mut open.jobs) {
            let answer = runtime.call(&job.caller, (job.request)(doc.clone()));
            self.answered(path, &answer, cx);
            (job.done)(self, answer, cx);
        }
        let answer = runtime.call(&caller(), Request::DocSave { doc });
        self.answered(path, &answer, cx);
        self.saved(path, answer, None, cx);
    }

    /// Says how a save went; `where_to`: the words for one that was not into the sorting.
    fn saved(&mut self, path: &Path, answer: Reply<Answer>, where_to: Option<String>, cx: &mut Context<Self>) {
        // The document's own log: the sorting shown may be an edit behind
        let edits = self.curations.get(path).map_or(0, |open| open.now().edits().len());
        let on_server = self.on_server(path);
        let conflict = match &answer {
            Err(RuntimeError::Conflict(why)) => Some(why.clone()),
            _ => None,
        };
        let status = match answer {
            Ok(_) if on_server => {
                saved_activity(format!("{} (on the server)", path.display()));
                format!("Curation saved on the server: {} ({edits} edits)", path.display())
            }
            Ok(_) => where_to.unwrap_or_else(|| {
                let file = path.join(CURATION_FILE);
                saved_activity(file.display().to_string());
                format!("Curation saved: {} ({edits} edits)", dspk_session::paths::short_path(&file))
            }),
            Err(e) => format!("Curation not saved: {e}"),
        };
        if let Some(open) = self.open.get_mut(path) {
            open.conflict = conflict;
        }
        self.refresh_runs(cx);
        self.say(status, cx);
        cx.emit(SynapseEvent::Curated(path.to_path_buf()));
        cx.notify();
    }

    /// Saves what this page alone holds: on its server, which has no core, or as a download to put
    /// into the .sorting.zarr folder (where the desktop and `dspk` read it).
    fn write_out(&mut self, path: PathBuf, cx: &mut Context<Self>) {
        let Some(now) = self.curations.get(&path).map(|open| open.now()) else { return };
        let log = now.log().clone();
        if remote::runs_alone() {
            let bytes = serde_json::to_vec_pretty(&log.file()).unwrap_or_default();
            if let Err(e) = remote::download(CURATION_FILE, &bytes, "application/json") {
                return self.say(format!("Curation not downloaded: {e:#}"), cx);
            }
            let said =
                format!("Curation downloaded ({} edits): put {CURATION_FILE} into {}", log.ops.len(), path.display());
            return self.written(path, said, cx);
        }
        // The server names its client; a guest's name says nothing more
        let named = |mut meta: crate::curation::EditMeta| {
            meta.by = meta.by.filter(|by| by != GUEST);
            meta
        };
        let call = dspk_electrophysiology::curation::service::SaveCall {
            path: path.to_string_lossy().into_owned(),
            meta: log.file().ops.into_iter().map(|e| named(e.meta)).collect(),
            undone: log.undone,
            ops: log.ops,
        };
        let edits = call.ops.len();
        let body = serde_json::to_vec(&call).unwrap_or_default();
        cx.spawn(async move |this, cx| {
            let plugin = dspk_electrophysiology::curation::service::PLUGIN;
            let saved = remote::plugin_call(plugin, "save", body).await;
            let _ = this.update(cx, |s, cx| match saved {
                Ok(_) => {
                    saved_activity(format!("{} (on the server)", path.display()));
                    let said = format!("Curation saved on the server: {} ({edits} edits)", path.display());
                    s.written(path, said, cx);
                }
                Err(e) => s.say(format!("Curation not saved: {e:#}"), cx),
            });
        })
        .detach();
    }

    /// What was written out is what the document holds as saved.
    fn written(&mut self, path: PathBuf, said: String, cx: &mut Context<Self>) {
        let ours = path.clone();
        let done = move |s: &mut Self, answer: Reply<Answer>, cx: &mut Context<Self>| {
            s.saved(&ours, answer, Some(said), cx);
        };
        self.ask(&path, |doc| Request::DocSave { doc }, done, cx);
    }

    /// Why the last save of `path` was refused: something else wrote the curation, or the sorting,
    /// since they were read. Answered with [`Self::discard`] or [`Self::keep_editing`].
    pub fn conflict(&self, path: &Path) -> Option<&str> {
        self.open.get(path)?.conflict.as_deref()
    }

    /// Goes on with the edits after a refused save.
    pub fn keep_editing(&mut self, path: &Path, cx: &mut Context<Self>) {
        if let Some(open) = self.open.get_mut(path) {
            open.conflict = None;
            cx.emit(SynapseEvent::Curated(path.to_path_buf()));
            cx.notify();
        }
    }

    /// Throws the unsaved edits away, everybody's, and goes on from the files as they are now.
    pub fn discard(&mut self, path: &Path, cx: &mut Context<Self>) {
        let ours = path.to_path_buf();
        let done = move |s: &mut Self, answer: Reply<Answer>, cx: &mut Context<Self>| match answer {
            Ok(_) => {
                // The sorting itself may be another: a page has a copy of it
                if s.on_server(&ours) {
                    s.close(&ours, cx);
                    s.load(ours.clone(), cx);
                } else {
                    s.keep_editing(&ours, cx);
                }
                s.refresh_runs(cx);
                s.say("The edits that were not saved were discarded, and the curation read again", cx);
            }
            Err(e) => s.say(format!("Not discarded: {e}"), cx),
        };
        self.ask(path, |doc| Request::DocDiscard { doc }, done, cx);
    }

    /// Whether the document of `path` is on the page's server.
    pub(super) fn on_server(&self, path: &Path) -> bool {
        self.open.get(path).is_some_and(|o| matches!(o.desk, Some(Desk::Server)))
    }
}

/// The units an apply says it made: `{"unit": id}` or `{"units": [ids]}` per edit.
fn units_made(made: &[Value]) -> Vec<usize> {
    let id = |v: &Value| v.as_u64().map(|u| u as usize);
    made.iter()
        .flat_map(|m| {
            let several = m["units"].as_array().into_iter().flatten().filter_map(id).collect::<Vec<_>>();
            id(&m["unit"]).into_iter().chain(several)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn the_units_an_edit_made_are_read_from_its_answer() {
        let made = [json!({"unit": 7}), Value::Null, json!({"units": [2, 3]})];
        assert_eq!(units_made(&made), [7, 2, 3]);
        assert!(units_made(&[]).is_empty());
    }
}
