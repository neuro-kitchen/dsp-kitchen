//! The session of the open recording's project, in the project's core ([`crate::data::core`]): the
//! document `session` that an agent, a script and a panel edit too. The app sends its edits as the
//! user, one after the other in the order made, off the UI thread; what is drawn is the core's own
//! copy, with no JSON in between.
//!
//! - An edit shows at once: it is made on what is shown, and sent. What is shown is always what the
//!   core holds with the edits still on their way made on it, so an edit the core refuses, or one
//!   that somebody else's change overtook, goes back by itself, and the status bar says why.
//! - Somebody else's edit is heard of (the core's events), never looked for.
//! - It is saved by itself a moment after it changes, as a session outside a project is. A file
//!   something else wrote meanwhile is not overwritten: the user picks what goes on
//!   ([`Store::session_conflict`]).

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::Mutex;

use dspk_core::Core;
use dspk_core::session::{KIND, OpenSession};
use gpui_kit::{AsyncApp, Subscription, WeakEntity};
use kitchen_client::{Answer, Caller, Change, DocInfo, Events, Reply, Request, Runtime as _, RuntimeError, Watched};
use kitchen_shell::closing::{self, Unsaved};
use kitchen_shell::people;

use super::document::Loaded;
use super::*;
use crate::data::core;

/// What follows the answer of a call.
type Done = Box<dyn FnOnce(&mut Store, Reply<Answer>, &mut Context<Store>)>;

/// A request not made yet; whoever takes it out makes it, holding the lock until it is answered.
type Slot = Arc<Mutex<Option<Request>>>;

/// What waits to be done to the document, the first one maybe on its way.
enum Step {
    Edit(Edit),
    Ask(Request, Done),
}

/// An edit shown already.
struct Edit {
    command: SessionCommand,
    /// What it made, by id: the edits after it name them.
    made: BTreeSet<String>,
}

/// A session open in a core.
pub(super) struct ProjectSession {
    pub(super) core: Core,
    /// Who opened it, for it to be closed by the same.
    caller: Caller,
    /// What it holds, as the core keeps it.
    open: Arc<OpenSession>,
    info: DocInfo,
    waiting: VecDeque<Step>,
    /// The call under way.
    calling: Option<Slot>,
    /// The save that comes once it stays unchanged for a while.
    saving: Option<Task<()>>,
    /// Why the last save was refused.
    not_saved: Option<RuntimeError>,
    /// The user went on after a refused save: these edits are not in the file yet.
    kept: bool,
    _events: Option<Task<()>>,
}

/// The sessions of projects the app has open, and what a run of theirs is doing.
#[derive(Default)]
pub(super) struct Projects {
    /// The open recording's.
    pub(super) session: Option<ProjectSession>,
    /// Those of recordings left, until what waits in them is done and saved.
    leaving: Vec<ProjectSession>,
    /// The session being opened, by how many were before it, and what follows once it is there.
    opening: Option<(u64, Vec<Loaded>)>,
    opened: u64,
    /// How videos are shown now, to be kept with the session once it stays the same for a while.
    displays: BTreeMap<String, serde_json::Value>,
    keeping: Option<Task<()>>,
    /// The runs of the open project ([`super::runs`]).
    pub(super) runs: super::runs::Heard,
    /// At the end of the program: what waits is done, and saved.
    ending: Option<Subscription>,
}

/// A session just opened, off the UI thread, and what tells of it.
struct Opened {
    core: Core,
    caller: Caller,
    open: Arc<OpenSession>,
    info: DocInfo,
    events: Events,
}

/// Opens the session of the project in `folder` as `caller` (blocking).
fn opened(folder: &Path, caller: Caller) -> Reply<Opened> {
    let core = core::of(folder)?;
    let info = core.local().open_doc(&caller, KIND, ".")?.info;
    let open = core.documents().path(&info.doc).map(|path| core.sessions().get(&path))?;
    let open = open.ok_or_else(|| RuntimeError::NotFound(format!("{}: its session is not open", folder.display())))?;
    let watched = Watched { docs: vec![info.doc.clone()], ..Default::default() };
    let events = core.local().subscribe(&caller, watched)?;
    Ok(Opened { core, caller, open, info, events })
}

impl Opened {
    fn session(self) -> (ProjectSession, Events) {
        let Self { core, caller, open, info, events } = self;
        let session = ProjectSession {
            core,
            caller,
            open,
            info,
            waiting: VecDeque::new(),
            calling: None,
            saving: None,
            not_saved: None,
            kept: false,
            _events: None,
        };
        (session, events)
    }
}

/// Who works in the app.
pub(super) fn caller() -> Caller {
    Caller::new(people::who(), "app")
}

/// Makes the request in `slot`; `None`: it is made already.
fn make(core: &Core, slot: &Slot) -> Option<Reply<Answer>> {
    let mut slot = slot.lock().unwrap_or_else(|e| e.into_inner());
    let request = slot.take()?;
    Some(core.local().call(&caller(), request))
}

/// The ids `doc` has.
fn ids(doc: &SessionDoc) -> BTreeSet<&String> {
    let nodes = doc.graph.nodes.iter().map(|n| &n.id);
    nodes.chain(doc.epochs.iter().map(|e| &e.id)).chain(doc.event_sets.iter().map(|s| &s.id)).collect()
}

/// The ids `after` has and `before` had not.
fn made(before: &SessionDoc, after: &SessionDoc) -> BTreeSet<String> {
    ids(after).difference(&ids(before)).map(|id| (*id).clone()).collect()
}

/// `doc` with the edits of `waiting` made on it. One that cannot be made any more is taken out, and
/// so are those after one that makes other things than when it was first made; why, for people.
fn with_waiting(mut doc: Arc<SessionDoc>, waiting: &mut VecDeque<Step>) -> (Arc<SessionDoc>, Option<String>) {
    let (mut lost, mut renamed) = (None, false);
    waiting.retain(|step| {
        let Step::Edit(edit) = step else { return true };
        if renamed {
            return false;
        }
        let before = doc.clone();
        if let Err(e) = apply(Arc::make_mut(&mut doc), edit.command.clone()) {
            lost = Some(e.to_string());
            return false;
        }
        renamed = made(&before, &doc) != edit.made;
        true
    });
    if renamed {
        lost = Some("somebody else changed the session at the same moment".into());
    }
    (doc, lost)
}

impl Projects {
    /// The session that is the document `doc`.
    fn of(&mut self, doc: &str) -> Option<&mut ProjectSession> {
        self.session.iter_mut().chain(&mut self.leaving).find(|s| s.info.doc == doc)
    }

    fn is_shown(&self, doc: &str) -> bool {
        self.session.as_ref().is_some_and(|s| s.info.doc == doc)
    }

    pub(super) fn is_opening(&self) -> bool {
        self.opening.is_some()
    }
}

impl Store {
    /// Opens the session `file` of the project `recording` is in, in the project's core, then runs
    /// `then`. Where no core can be made (a folder that cannot be written) the app reads and writes
    /// the file itself.
    pub(super) fn open_session(&mut self, recording: &Path, file: PathBuf, then: Loaded, cx: &mut Context<Self>) {
        if self.doc_path.as_ref() == Some(&file) {
            return match &mut self.projects.opening {
                // Another recording of the same project
                Some((_, waiting)) => waiting.push(then),
                None => then(self, cx),
            };
        }
        if crate::data::jobs::project_of(recording).session_file() != file {
            return self.switch_document(file, Some(then), cx);
        }
        self.leave_document(cx);
        self.doc_path = Some(file.clone());
        let folder = core::folder_of(recording);
        let folder = folder.canonicalize().unwrap_or(folder);
        if let Some(at) = self.projects.leaving.iter().position(|left| left.core.folder() == folder) {
            // Back before it was closed
            let session = self.projects.leaving.remove(at);
            self.work_in(session, cx);
            cx.emit(AppEvent::Document(Changed::Views));
            return then(self, cx);
        }
        self.projects.opened += 1;
        let ours = self.projects.opened;
        self.projects.opening = Some((ours, vec![then]));
        let caller = caller();
        let open = cx.background_spawn(async move { opened(&folder, caller) });
        cx.spawn(async move |this, cx| {
            let opened = open.await;
            let _ = this.update(cx, |s, cx| {
                if s.projects.opening.as_ref().is_none_or(|(asked, _)| *asked != ours) {
                    // Another project was opened meanwhile
                    if let Ok(opened) = opened {
                        let _ = opened.core.local().close_doc(&opened.caller, &opened.info.doc);
                    }
                    return;
                }
                let waiting = s.projects.opening.take().map(|(_, waiting)| waiting).unwrap_or_default();
                let then =
                    move |s: &mut Store, cx: &mut Context<Store>| waiting.into_iter().for_each(|then| then(s, cx));
                match opened {
                    Ok(opened) => {
                        let (mut session, events) = opened.session();
                        let doc = session.info.doc.clone();
                        session._events = Some(cx.spawn(async move |this, cx| listen(this, doc, events, cx).await));
                        s.work_in(session, cx);
                        cx.emit(AppEvent::Document(Changed::Views));
                        then(s, cx);
                        cx.notify();
                    }
                    Err(e) => {
                        tracing::warn!("{}: no core has it: {e}", file.display());
                        s.attach_document_then(file, Some(Box::new(then)), cx);
                    }
                }
            });
        })
        .detach();
    }

    fn work_in(&mut self, mut session: ProjectSession, cx: &mut Context<Self>) {
        self.doc = with_waiting(session.open.doc(), &mut session.waiting).0;
        self.follow_runs_of(&session.core, cx);
        self.projects.session = Some(session);
        // What was left in it when the project was open before
        self.save_soon(cx);
        if self.projects.ending.is_none() {
            self.projects.ending = Some(cx.on_app_quit(|s, cx| {
                s.save_sessions_now(cx);
                async {}
            }));
            let store = cx.weak_entity();
            closing::register(cx, move |cx| unsaved(&store, cx));
        }
    }

    /// Leaves the open project: its session is saved and closed once what waits in it is done, and
    /// not before the run of it that the app shows has ended (what it made goes in the session).
    pub(super) fn leave_project(&mut self, cx: &mut Context<Self>) {
        self.keep_displays(cx);
        self.projects.opening = None;
        let Some(mut session) = self.projects.session.take() else { return };
        session.saving = None;
        let (doc, core) = (session.info.doc.clone(), session.core.clone());
        self.projects.leaving.push(session);
        if !self.leave_runs(&core) {
            self.close_left(&doc, cx);
        }
    }

    /// Saves and closes the sessions left in `core`, whose run has ended.
    pub(super) fn close_left_in(&mut self, core: &Core, cx: &mut Context<Self>) {
        let of = self.projects.leaving.iter().filter(|s| s.core.folder() == core.folder());
        for doc in of.map(|s| s.info.doc.clone()).collect::<Vec<_>>() {
            self.close_left(&doc, cx);
        }
    }

    fn close_left(&mut self, doc: &str, cx: &mut Context<Self>) {
        let Some(session) = self.projects.of(doc) else { return };
        let caller = session.caller.clone();
        let unsaved = session.core.documents().info(doc).is_ok_and(|now| now.unsaved);
        if unsaved || !session.waiting.is_empty() {
            let (ours, save) = (doc.to_string(), Request::DocSave { doc: doc.into() });
            self.ask_of(doc, save, move |s, answer, cx| s.saved(&ours, answer, cx), cx);
        }
        // Closed by who opened it, whoever works in the app now. One that could not be saved stays:
        // the app asks about it before it ends
        let ours = doc.to_string();
        let close = move |s: &mut Self, _: Reply<Answer>, _: &mut Context<Self>| {
            let gone = |left: &ProjectSession| left.info.doc == ours && left.not_saved.is_none();
            let Some(at) = s.projects.leaving.iter().position(gone) else { return };
            let left = s.projects.leaving.swap_remove(at);
            let _ = left.core.local().close_doc(&caller, &ours);
        };
        self.ask_of(doc, Request::Docs, close, cx);
    }

    /// `video` is shown so: kept with the session once it stays the same for a while (a slider
    /// dragged is one change of it).
    pub(super) fn display_soon(&mut self, video: String, display: serde_json::Value, cx: &mut Context<Self>) {
        self.projects.displays.insert(video, display);
        self.projects.keeping = Some(cx.spawn(async move |this, cx| {
            cx.background_executor().timer(crate::data::writer::QUIET).await;
            let _ = this.update(cx, |s, cx| s.keep_displays(cx));
        }));
    }

    /// How `video` is shown, when that is not in the session yet.
    pub(super) fn display_now(&self, video: &str) -> Option<&serde_json::Value> {
        self.projects.displays.get(video)
    }

    fn keep_displays(&mut self, cx: &mut Context<Self>) {
        self.projects.keeping = None;
        for (name, display) in std::mem::take(&mut self.projects.displays) {
            let _ = self.execute(SessionCommand::SetVideo { name, display }, cx);
        }
    }

    /// Whether the session is a project's, in a core: what a run of the core can work on.
    pub fn in_core(&self) -> bool {
        self.projects.session.is_some()
    }

    /// Whether `doc`, a document of a core, is a session the app has open or is leaving.
    pub fn has_session(&self, doc: &str) -> bool {
        self.projects.session.iter().chain(&self.projects.leaving).any(|s| s.info.doc == doc)
    }

    /// Sends `command`, made on `before` and shown already.
    pub(super) fn send_edit(&mut self, before: &SessionDoc, command: SessionCommand, cx: &mut Context<Self>) {
        let made = made(before, &self.doc);
        let Some(session) = &mut self.projects.session else { return };
        session.try_again();
        session.waiting.push_back(Step::Edit(Edit { command, made }));
        let doc = session.info.doc.clone();
        self.pump(&doc, cx);
    }

    /// Makes `request` once the edits made so far are in, then `done`. Nothing without a core.
    pub(super) fn ask_session(
        &mut self,
        request: impl FnOnce(String) -> Request,
        done: impl FnOnce(&mut Self, Reply<Answer>, &mut Context<Self>) + 'static,
        cx: &mut Context<Self>,
    ) {
        let Some(doc) = self.projects.session.as_ref().map(|s| s.info.doc.clone()) else { return };
        self.ask_of(&doc, request(doc.clone()), done, cx);
    }

    fn ask_of(
        &mut self,
        doc: &str,
        request: Request,
        done: impl FnOnce(&mut Self, Reply<Answer>, &mut Context<Self>) + 'static,
        cx: &mut Context<Self>,
    ) {
        let Some(session) = self.projects.of(doc) else { return };
        session.waiting.push_back(Step::Ask(request, Box::new(done)));
        self.pump(doc, cx);
    }

    /// Makes the first waiting call of `doc`, unless one is under way.
    fn pump(&mut self, doc: &str, cx: &mut Context<Self>) {
        let Some(session) = self.projects.of(doc).filter(|s| s.calling.is_none()) else { return };
        let revision = session.info.revision;
        let request = match session.waiting.front() {
            None => return,
            Some(Step::Ask(request, _)) => request.clone(),
            Some(Step::Edit(edit)) => edit_request(doc, &edit.command, Some(revision)),
        };
        let slot: Slot = Arc::new(Mutex::new(Some(request)));
        session.calling = Some(slot.clone());
        let (core, doc) = (session.core.clone(), doc.to_string());
        let call = cx.background_spawn({
            let slot = slot.clone();
            async move { make(&core, &slot) }
        });
        cx.spawn(async move |this, cx| {
            let answer = call.await;
            let _ = this.update(cx, |s, cx| {
                // Unless the program made it itself, about to end
                let ours =
                    s.projects.of(&doc).is_some_and(|s| s.calling.as_ref().is_some_and(|c| Arc::ptr_eq(c, &slot)));
                if let Some(answer) = answer.filter(|_| ours) {
                    s.answered(&doc, answer, cx);
                }
            });
        })
        .detach();
    }

    /// The first waiting call of `doc` is answered.
    fn answered(&mut self, doc: &str, answer: Reply<Answer>, cx: &mut Context<Self>) {
        let Some(session) = self.projects.of(doc) else { return };
        session.calling = None;
        let now = session.core.documents().info(doc).unwrap_or_else(|_| session.info.clone());
        let own = matches!(answer, Ok(Answer::Applied { .. })) as u64;
        // Somebody else's change, or an undo: what is shown was not made on it
        let overtaken = now.revision != session.info.revision + own;
        session.info = now;
        let mut said = None;
        let mut done = None;
        let conflict = matches!(answer, Err(RuntimeError::Conflict(_)));
        match session.waiting.front() {
            // Made again on what the core holds now
            Some(Step::Edit(_)) if conflict => {}
            Some(Step::Edit(_)) => {
                session.waiting.pop_front();
                said = answer.as_ref().err().map(ToString::to_string);
            }
            Some(Step::Ask(..)) => {
                if let Some(Step::Ask(_, then)) = session.waiting.pop_front() {
                    done = Some(then);
                }
            }
            None => {}
        }
        if overtaken {
            // A whole graph made from the one before would take the other's change away
            let stale =
                |step: &Step| matches!(step, Step::Edit(e) if matches!(e.command, SessionCommand::SetGraph { .. }));
            let waited = session.waiting.len();
            session.waiting.retain(|step| !stale(step));
            if session.waiting.len() < waited {
                said = Some("the pipeline was changed at the same moment: look at it, and do it again".into());
            }
        }
        self.settle(doc, said, cx);
        if let Some(done) = done {
            done(self, answer, cx);
        }
        self.pump(doc, cx);
    }

    /// Shows what the core holds of `doc`, with the edits on their way made on it. `said`: why one
    /// was not made.
    fn settle(&mut self, doc: &str, said: Option<String>, cx: &mut Context<Self>) {
        let shown = self.projects.is_shown(doc);
        let Some(session) = self.projects.of(doc) else { return };
        let (now, lost) = with_waiting(session.open.doc(), &mut session.waiting);
        if shown {
            self.show(now, cx);
            self.save_soon(cx);
        }
        if let Some(why) = said.or(lost) {
            self.set_status(format!("Not done: {why}"), cx);
        }
    }

    /// Draws `doc` in place of what is shown.
    fn show(&mut self, doc: Arc<SessionDoc>, cx: &mut Context<Self>) {
        let before = std::mem::replace(&mut self.doc, doc);
        if Arc::ptr_eq(&before, &self.doc) || before == self.doc {
            return;
        }
        // A view opened here has the core's own name for the cache of its chain
        let kept = |v: &&ViewDoc| before.view(&v.id).is_some_and(|b| b.drv_id != v.drv_id && b.ops == v.ops);
        let renamed: Vec<String> = self.doc.views.iter().filter(kept).map(|v| v.id.clone()).collect();
        for change in diff(&before, &self.doc) {
            self.changed(&change, cx);
            cx.emit(AppEvent::Document(change));
        }
        for id in &renamed {
            self.rebuild_preview(id, cx);
        }
        if before.event_sets != self.doc.event_sets {
            self.read_event_tables(cx);
        }
        cx.notify();
    }

    /// Something else than an answer said that `doc` changed: when it is somebody else's edit, it is
    /// shown. With a call under way its answer shows both.
    fn heard(&mut self, doc: &str, cx: &mut Context<Self>) {
        let Some(session) = self.projects.of(doc).filter(|s| s.calling.is_none()) else { return };
        let Ok(now) = session.core.documents().info(doc) else { return };
        let changed = now.revision != session.info.revision;
        session.info = now;
        if changed {
            session.try_again();
            self.settle(doc, None, cx);
        }
    }

    /// Saves the session once it stays unchanged for a while, unless the last save waits for the
    /// user to say what goes on.
    fn save_soon(&mut self, cx: &mut Context<Self>) {
        let Some(session) = &mut self.projects.session else { return };
        // One that was refused is tried again with the next change
        if session.not_saved.is_some() || !session.info.unsaved {
            return;
        }
        session.saving = Some(cx.spawn(async move |this, cx| {
            cx.background_executor().timer(crate::data::writer::QUIET).await;
            let _ = this.update(cx, |s, cx| s.save_project(cx));
        }));
    }

    /// Saves the project's session now, once the edits made so far are in.
    fn save_project(&mut self, cx: &mut Context<Self>) {
        let Some(doc) = self.projects.session.as_ref().map(|s| s.info.doc.clone()) else { return };
        self.ask_session(|doc| Request::DocSave { doc }, move |s, answer, cx| s.saved(&doc, answer, cx), cx);
    }

    fn saved(&mut self, doc: &str, answer: Reply<Answer>, cx: &mut Context<Self>) {
        let not_saved = answer.err();
        let status = not_saved.as_ref().map(|e| format!("The session is not saved: {e}"));
        let shown = self.projects.is_shown(doc);
        let Some(session) = self.projects.of(doc) else { return };
        let asked = session.conflict().is_some();
        session.not_saved = not_saved;
        session.kept = false;
        if session.not_saved.is_some() {
            session.saving = None;
        }
        if asked != session.conflict().is_some() {
            cx.emit(AppEvent::Document(Changed::Files));
        }
        match status {
            Some(status) => self.set_status(status, cx),
            None if shown => self.prune_chains(),
            None => {}
        }
    }

    /// Does what waits and saves, before the program ends: every call on this thread, over when this
    /// returns.
    fn save_sessions_now(&mut self, cx: &mut Context<Self>) {
        self.keep_displays(cx);
        let open = self.projects.session.iter().chain(&self.projects.leaving);
        for doc in open.map(|s| s.info.doc.clone()).collect::<Vec<_>>() {
            let Some(session) = self.projects.of(&doc) else { continue };
            let core = session.core.clone();
            session.saving = None;
            // The one under way: waited for when it began, else made here with the others
            let made = session
                .calling
                .take()
                .is_some_and(|slot| slot.lock().unwrap_or_else(|e| e.into_inner()).take().is_none());
            let mut steps = std::mem::take(&mut session.waiting);
            if made {
                steps.pop_front();
            }
            for step in steps {
                let (request, done) = match step {
                    Step::Edit(edit) => (edit_request(&doc, &edit.command, None), None),
                    Step::Ask(request, done) => (request, Some(done)),
                };
                let answer = core.local().call(&caller(), request);
                match (done, answer) {
                    (Some(done), answer) => done(self, answer, cx),
                    (None, Err(e)) => self.set_status(format!("Not done: {e}"), cx),
                    (None, Ok(_)) => {}
                }
            }
            if self.projects.is_shown(&doc) {
                let answer = core.local().call(&caller(), Request::DocSave { doc: doc.clone() });
                self.saved(&doc, answer, cx);
                self.heard(&doc, cx);
            }
        }
    }

    /// Takes the last change of the session back, whoever made it (`redo`: puts it again).
    pub(super) fn undo_in_core(&mut self, redo: bool, cx: &mut Context<Self>) {
        let done = move |s: &mut Self, answer: Reply<Answer>, cx: &mut Context<Self>| {
            let said = match answer {
                Ok(_) if redo => "Redone".to_string(),
                Ok(_) => "Undone".into(),
                Err(RuntimeError::Invalid(_)) if redo => "Nothing to redo".into(),
                Err(RuntimeError::Invalid(_)) => "Nothing to undo".into(),
                Err(e) => format!("Not {}: {e}", if redo { "redone" } else { "undone" }),
            };
            s.set_status(said, cx);
        };
        self.ask_session(|doc| Request::DocUndo { doc, redo }, done, cx);
    }

    /// Why the last save of the session was refused: something else wrote its file since it was
    /// read. Answered with [`Self::discard_session`] or [`Self::keep_session`].
    pub fn session_conflict(&self) -> Option<&str> {
        self.projects.session.as_ref()?.conflict()
    }

    /// Goes on with the edits after a refused save: saved again with the next one.
    pub fn keep_session(&mut self, cx: &mut Context<Self>) {
        if let Some(session) = &mut self.projects.session {
            session.not_saved = None;
            session.kept = session.info.unsaved;
            cx.emit(AppEvent::Document(Changed::Files));
        }
    }

    /// Throws the edits not saved away, everybody's, and goes on from the file as it is now.
    pub fn discard_session(&mut self, cx: &mut Context<Self>) {
        let done = |s: &mut Self, answer: Reply<Answer>, cx: &mut Context<Self>| match answer {
            Ok(_) => {
                s.keep_session(cx);
                s.set_status("The edits that were not saved were discarded, and the session read again", cx);
            }
            Err(e) => s.set_status(format!("Not discarded: {e}"), cx),
        };
        self.ask_session(|doc| Request::DocDiscard { doc }, done, cx);
    }
}

impl ProjectSession {
    pub(super) fn doc(&self) -> &str {
        &self.info.doc
    }

    /// A save that could not be made (a full disk) is made again; one that waits for the user is not.
    fn try_again(&mut self) {
        if self.conflict().is_none() {
            self.not_saved = None;
        }
    }

    fn conflict(&self) -> Option<&str> {
        match &self.not_saved {
            Some(RuntimeError::Conflict(why)) => Some(why),
            _ => None,
        }
    }
}

fn edit_request(doc: &str, command: &SessionCommand, if_revision: Option<u64>) -> Request {
    // A command is plain data: it is JSON whatever it holds. The core refuses a null, saying so
    let edit = serde_json::to_value(command).unwrap_or_default();
    Request::DocApply { doc: doc.into(), edits: vec![edit], if_revision }
}

/// Waits for what is told of `doc`, until it is no longer open here.
async fn listen(this: WeakEntity<Store>, doc: String, mut events: Events, cx: &mut AsyncApp) {
    while let Some(event) = events.next().await {
        if matches!(event.change, Change::Doc { .. } | Change::Missed { .. })
            && this.update(cx, |s, cx| s.heard(&doc, cx)).is_err()
        {
            return;
        }
    }
}

/// The sessions the app could not save, for the question it asks before it closes. One that waits to
/// be saved is saved as the program ends.
fn unsaved(store: &WeakEntity<Store>, cx: &gpui_kit::App) -> Vec<Unsaved> {
    let Some(store) = store.upgrade() else { return Vec::new() };
    let projects = &store.read(cx).projects;
    let kept = projects
        .session
        .iter()
        .chain(&projects.leaving)
        .filter(|s| (s.not_saved.is_some() || s.kept) && s.info.unsaved);
    kept.map(|session| {
        let name = file_label(session.core.folder());
        let store = store.clone();
        Unsaved {
            what: format!("the session of {name}").into(),
            save: std::rc::Rc::new(move |_, cx| store.update(cx, |s, cx| s.save_sessions_now(cx))),
        }
    })
    .collect()
}

#[cfg(test)]
mod tests {
    use dspk_session::epoch::EpochDoc;

    use super::*;

    fn epoch(id: &str, name: &str) -> EpochDoc {
        EpochDoc {
            id: id.into(),
            recording: "/data/rec.bin".into(),
            name: name.into(),
            kind: "epoch".into(),
            start_sec: 0.0,
            end_sec: 1.0,
            notes: String::new(),
        }
    }

    /// `commands` made on `doc`, as they wait for the core.
    fn waiting(doc: &Arc<SessionDoc>, commands: Vec<SessionCommand>) -> VecDeque<Step> {
        let mut doc = doc.clone();
        let edit = |command: SessionCommand| {
            let before = doc.clone();
            apply(Arc::make_mut(&mut doc), command.clone()).unwrap();
            Step::Edit(Edit { command, made: made(&before, &doc) })
        };
        commands.into_iter().map(edit).collect()
    }

    fn names(doc: &SessionDoc) -> Vec<&str> {
        doc.epochs.iter().map(|e| e.name.as_str()).collect()
    }

    fn with(epochs: Vec<EpochDoc>) -> Arc<SessionDoc> {
        let mut doc = SessionDoc::default();
        apply(&mut doc, SessionCommand::SetEpochs { epochs }).unwrap();
        Arc::new(doc)
    }

    #[test]
    fn edits_on_their_way_are_made_on_what_the_core_holds_now() {
        let rename = |id: &str, name: &str| SessionCommand::SetEpochs { epochs: vec![epoch(id, name)] };
        let before = with(vec![epoch("a", "rest"), epoch("b", "task")]);
        let mut edits = waiting(&before, vec![rename("a", "rest 1"), rename("b", "task 1")]);
        let now = with(vec![epoch("a", "rest"), epoch("b", "task"), epoch("c", "theirs")]);
        let (shown, lost) = with_waiting(now, &mut edits);
        assert_eq!((names(&shown), lost, edits.len()), (vec!["rest 1", "task 1", "theirs"], None, 2));
    }

    #[test]
    fn an_edit_that_makes_something_else_now_takes_those_after_it_along() {
        let add = |name: &str| SessionCommand::SetEpochs { epochs: vec![epoch("", name)] };
        let before = with(Vec::new());
        let mut edits = waiting(&before, vec![add("mine"), add("mine 2")]);
        // Somebody else's took the id the first one had
        let now = waiting(&before, vec![add("theirs")]);
        let Some(Step::Edit(theirs)) = now.front() else { panic!("an edit") };
        let mut now = before.clone();
        apply(Arc::make_mut(&mut now), theirs.command.clone()).unwrap();
        let (shown, lost) = with_waiting(now, &mut edits);
        assert_eq!((names(&shown), edits.len()), (vec!["theirs", "mine"], 1));
        assert!(lost.is_some());
    }
}
