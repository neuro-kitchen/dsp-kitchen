//! A sorting opened ([`OpenSorting`]) and what is heard of its curation: a task waits on the
//! document's events, whoever made them, and the curated sorting the views draw is made off the UI
//! thread after each. Nothing is asked at intervals.
//!
//! On a page the document is its server's. The page has the sorting and asks for the log after a
//! change ([`Mirror`]), so that it draws from the same place as the desktop. A server started again
//! does not have the document any more: the page opens it again, and makes again the edits nobody
//! had saved, or keeps them aside ([`super::replay`]).

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use dspk_electrophysiology::curation::open::{Curated, Following};
use dspk_synapse::curation::CurationFile;
use gpui_kit::{Context, Task};
use kitchen_client::{Caller, Change, DocInfo, Events, Reply, Request, RuntimeError};
use serde_json::json;

use super::curation::Job;
use super::desk::{Desk, info_of};
use super::replay::again;
use super::{SynapseEvent, SynapseState};
use crate::curation::Curation;
use crate::sorting::SortingData;

/// A sorting opened, and its curation.
pub(super) struct OpenSorting {
    /// `None`: its curation could not be opened. It is shown as the sorter wrote it, and not edited.
    pub(super) desk: Option<Desk>,
    /// Who opened the document, for it to be closed by the same.
    pub(super) caller: Caller,
    pub(super) info: DocInfo,
    /// The sorting with the edits made, as last computed: what is drawn.
    pub(super) shown: Arc<SortingData>,
    /// The edits `shown` has; `None`: its curation is not open.
    pub(super) drawn: Option<Curated>,
    /// The calls that change the document, in the order made, and whether one is under way.
    pub(super) jobs: VecDeque<Job>,
    pub(super) busy: bool,
    /// The document went, and is being opened again.
    pub(super) reopening: bool,
    /// Why the last save was refused.
    pub(super) conflict: Option<String>,
    /// The curated sorting is being computed.
    drawing: bool,
    mirror: Option<Mirror>,
    _events: Option<Task<()>>,
}

/// The curation of a document on the page's server, followed here.
pub(super) struct Mirror {
    pub(super) following: Following,
    /// The revision whose log it has.
    pub(super) revision: u64,
    /// The log is being asked for.
    asking: bool,
}

impl Mirror {
    pub(super) fn new(following: Following, revision: u64) -> Self {
        Self { following, revision, asking: false }
    }
}

impl OpenSorting {
    /// `drawn` is computed already.
    pub(super) fn new(desk: Desk, caller: Caller, info: DocInfo, drawn: Curated) -> Self {
        Self { desk: Some(desk), drawn: Some(drawn.clone()), ..Self::uncurated(caller, drawn.sorting()) }.with(info)
    }

    fn with(mut self, info: DocInfo) -> Self {
        self.info = info;
        self
    }

    /// A sorting whose curation could not be opened.
    pub(super) fn uncurated(caller: Caller, shown: Arc<SortingData>) -> Self {
        Self {
            desk: None,
            caller,
            info: DocInfo::default(),
            shown,
            drawn: None,
            jobs: VecDeque::new(),
            busy: false,
            reopening: false,
            conflict: None,
            drawing: false,
            mirror: None,
            _events: None,
        }
    }

    /// Nothing unsaved, and nothing under way.
    fn idle(&self) -> bool {
        !self.info.unsaved && !self.busy && !self.reopening && self.jobs.is_empty()
    }

    pub(super) fn with_mirror(mut self, mirror: Option<Mirror>) -> Self {
        self.mirror = mirror;
        self
    }
}

/// The log of the open document `doc` on the page's server.
pub(super) async fn log_of(desk: &Desk, caller: &Caller, doc: &str) -> Reply<Curation> {
    let file = desk.method(caller, "curation.log", json!({ "doc": doc })).await?;
    let file: CurationFile = serde_json::from_value(file).map_err(|e| RuntimeError::Invalid(e.to_string()))?;
    Ok(Curation::from_file(file))
}

impl SynapseState {
    /// Waits for what is told of `path`'s document, until it is no longer open here.
    pub(super) fn listen(&mut self, path: &Path, mut events: Events, cx: &mut Context<Self>) {
        let ours = path.to_path_buf();
        let task = cx.spawn(async move |this, cx| {
            while let Some(event) = events.next().await {
                if this.update(cx, |s, cx| s.heard(&ours, event.change, cx)).is_err() {
                    return;
                }
            }
            let _ = this.update(cx, |s, cx| s.reopen(&ours, cx));
        });
        if let Some(open) = self.open.get_mut(path) {
            open._events = Some(task);
        }
    }

    fn heard(&mut self, path: &Path, change: Change, cx: &mut Context<Self>) {
        match change {
            Change::Doc { info, closed, .. } => {
                let ours = self.open.get(path).is_some_and(|o| o.info.doc == info.doc);
                if ours && closed {
                    self.reopen(path, cx);
                } else {
                    self.told(path, info, cx);
                }
            }
            Change::Missed { .. } => self.look_again(path, cx),
            Change::Run { .. } | Change::Overview { .. } => {}
        }
    }

    /// Asks where the document is, after events were missed.
    fn look_again(&mut self, path: &Path, cx: &mut Context<Self>) {
        let Some(open) = self.open.get(path) else { return };
        let Some(desk) = open.desk.clone() else { return };
        let (caller, doc, path) = (open.caller.clone(), open.info.doc.clone(), path.to_path_buf());
        cx.spawn(async move |this, cx| {
            let answer = desk.call(&caller, Request::DocGet { doc }).await;
            let _ = this.update(cx, |s, cx| match answer.and_then(info_of) {
                Ok(info) => s.told(&path, info, cx),
                Err(RuntimeError::NotFound(_)) => s.reopen(&path, cx),
                // The next event says where it is
                Err(e) => tracing::warn!("{}: {e}", path.display()),
            });
        })
        .detach();
    }

    /// The document of `path` is where `info` says.
    pub(super) fn told(&mut self, path: &Path, info: DocInfo, cx: &mut Context<Self>) {
        let Some(open) = self.open.get_mut(path) else { return };
        // An answer and its event may come in either order
        if info.doc != open.info.doc || info.revision < open.info.revision {
            return;
        }
        let changed = info != open.info;
        open.info = info;
        // The log follows, and the sorting it makes
        if self.read_log(path, cx) {
            return;
        }
        if !self.draw(path, cx) && changed {
            // Saved, for one
            self.curated(path, cx);
        }
    }

    /// Asks the page's server for the log, unless the one here is as new as the document; whether
    /// one is on its way.
    fn read_log(&mut self, path: &Path, cx: &mut Context<Self>) -> bool {
        let Some(open) = self.open.get_mut(path) else { return false };
        let (Some(desk), Some(mirror)) = (open.desk.clone(), open.mirror.as_mut()) else { return false };
        if mirror.asking || mirror.revision == open.info.revision {
            return mirror.asking;
        }
        mirror.asking = true;
        let (caller, info, path) = (open.caller.clone(), open.info.clone(), path.to_path_buf());
        cx.spawn(async move |this, cx| {
            let log = log_of(&desk, &caller, &info.doc).await;
            let _ = this.update(cx, |s, cx| {
                let open = s.open.get_mut(&path).filter(|o| o.info.doc == info.doc);
                let Some(mirror) = open.and_then(|o| o.mirror.as_mut()) else { return };
                mirror.asking = false;
                match log {
                    Ok(log) => {
                        // It may be newer than this: then it is asked for once more
                        mirror.revision = info.revision;
                        mirror.following.set(&log);
                        if !s.draw(&path, cx) {
                            s.curated(&path, cx);
                        }
                        s.read_log(&path, cx);
                    }
                    // Asked again with the next event
                    Err(e) => {
                        let status = format!("The curation on the server was not read: {e}");
                        s.store.update(cx, |st, cx| st.set_status(status, cx));
                    }
                }
            });
        })
        .detach();
        true
    }

    /// Shows the curated sorting as the edits are now, computing it first where nobody did; whether
    /// it is another than the one shown.
    pub(super) fn draw(&mut self, path: &Path, cx: &mut Context<Self>) -> bool {
        let Some(now) = self.curations.get(path).map(|open| open.now()) else { return false };
        let Some(open) = self.open.get_mut(path) else { return false };
        if let Some(sorting) = now.ready() {
            open.drawn = Some(now);
            if Arc::ptr_eq(&sorting, &open.shown) {
                return false;
            }
            open.shown = sorting;
            self.curated(path, cx);
            return true;
        }
        if !open.drawing {
            open.drawing = true;
            let path = path.to_path_buf();
            let work = cx.background_executor().spawn(async move { now.sorting() });
            cx.spawn(async move |this, cx| {
                work.await;
                let _ = this.update(cx, |s, cx| {
                    if let Some(open) = s.open.get_mut(&path) {
                        open.drawing = false;
                        // Edited meanwhile: the newer one is computed
                        s.draw(&path, cx);
                    }
                });
            })
            .detach();
        }
        true
    }

    fn curated(&mut self, path: &Path, cx: &mut Context<Self>) {
        self.store.update(cx, |s, cx| s.redraw(cx));
        cx.emit(SynapseEvent::Curated(path.to_path_buf()));
        cx.notify();
    }

    /// Opens the document of `path` again: the runtime does not have it any more.
    fn reopen(&mut self, path: &Path, cx: &mut Context<Self>) {
        let curations = self.curations.clone();
        let known = curations.get(path).map(|open| open.now().log().clone());
        let Some(open) = self.open.get_mut(path).filter(|o| !o.reopening) else { return };
        // A document of this program took its log with it: the one drawn is left
        let was = known.or_else(|| open.drawn.as_ref().map(|d| d.log().clone())).unwrap_or_default();
        let was_unsaved = open.info.unsaved;
        // An edit heard of whose log had not arrived
        let behind = was_unsaved && open.mirror.as_ref().is_some_and(|m| m.revision != open.info.revision);
        let Some(desk) = open.desk.clone() else { return };
        open.reopening = true;
        let (caller, mirrored) = (open.caller.clone(), open.mirror.is_some());
        let path = path.to_path_buf();
        cx.spawn(async move |this, cx| {
            let opened = async {
                let (info, events) = desk.open(&caller, path.to_string_lossy().into_owned()).await?;
                let log = if mirrored {
                    log_of(&desk, &caller, &info.doc).await?
                } else {
                    curations.get(&path).map(|open| open.now().log().clone()).unwrap_or_default()
                };
                let (info, left) = again(&desk, &caller, info, &log, (&was, was_unsaved)).await;
                Ok::<_, RuntimeError>((info, events, log, left))
            };
            let opened = opened.await;
            let _ = this.update(cx, |s, cx| {
                let Some(open) = s.open.get_mut(&path) else { return };
                open.reopening = false;
                match opened {
                    Ok((info, events, log, left)) => {
                        // Told of anew: the revisions are another document's
                        open.info = DocInfo { revision: 0, ..info.clone() };
                        if let Some(mirror) = open.mirror.as_mut() {
                            mirror.following.set(&log);
                            mirror.revision = 0;
                            mirror.asking = false;
                        }
                        s.listen(&path, events, cx);
                        s.told(&path, info, cx);
                        s.pump(&path, cx);
                        if let Some(why) = left {
                            s.keep(&path, why, was, cx);
                        }
                        if behind {
                            s.say("The curation was opened again: look whether your last edit is there", cx);
                        }
                    }
                    Err(e) => {
                        open.desk = None;
                        open.info.unsaved = false;
                        let waiting = std::mem::take(&mut open.jobs).len();
                        if was_unsaved {
                            s.keep(&path, format!("it could not be opened again: {e}"), was, cx);
                        }
                        let mut status = format!("{}: the curation is no longer open: {e}", path.display());
                        if waiting > 0 {
                            status += &format!(" ({waiting} changes asked for meanwhile were not made)");
                        }
                        s.say(status, cx);
                        s.curated(&path, cx);
                    }
                }
            });
        })
        .detach();
    }

    /// Lets the sorting at `path` go: its document is closed here.
    pub(super) fn close(&mut self, path: &Path, cx: &mut Context<Self>) {
        let Some(open) = self.open.remove(path) else { return };
        let Some(desk) = open.desk else { return };
        let (caller, doc) = (open.caller, open.info.doc);
        cx.spawn(async move |_, _| {
            let _ = desk.call(&caller, Request::DocClose { doc }).await;
        })
        .detach();
    }

    /// Closes the sortings no view of the session shows any more, those with nothing unsaved: the
    /// others stay, and are asked about when the app closes. A page keeps what it read.
    pub(super) fn close_unused(&mut self, cx: &mut Context<Self>) {
        if cfg!(target_family = "wasm") {
            return;
        }
        let mut used: Vec<PathBuf> = self.standalone_sorting.iter().cloned().collect();
        used.extend(self.opening_with.iter().map(|(_, sorting)| sorting.clone()));
        for view in &self.store.read(cx).doc.views {
            used.extend(crate::spikes::runs::listed(Some(view), None));
        }
        let unused = self.open.iter().filter(|(path, o)| !used.contains(*path) && o.idle());
        for path in unused.map(|(path, _)| path.clone()).collect::<Vec<_>>() {
            self.close(&path, cx);
        }
    }
}
