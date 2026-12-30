//! The open document of a session ([`SessionDocument`]).

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use dspk_session::command::{SessionCommand, apply};
use dspk_session::derived::{epochs, events};
use dspk_session::epoch::{EpochDoc, EventSetDoc, lacking};
use dspk_session::graph::NodeKind;
use dspk_session::results::{MADE_BY, made_by_dspk, project_of};
use dspk_session::session::SessionDoc;
use kitchen_client::{Caller, Document, Reach, Reply, RuntimeError};
use kitchen_services::project::{DataFile, ProjectFile, ProjectLayout};
use serde::Deserialize as _;
use serde_json::{Map, Value, json};

use super::{Around, OpenSession};
use crate::core::APP;
use crate::{failed, sources};

/// The changes kept to take back.
const UNDO_DEPTH: usize = 200;

pub(super) struct SessionDocument {
    around: Around,
    open: Arc<OpenSession>,
    /// The project whose session it is; `None`: a session kept in a file of its own.
    project: Option<ProjectLayout>,
    doc: SessionDoc,
    /// The document before each change, the last one last.
    before: Vec<SessionDoc>,
    /// What was undone, the last undone last.
    undone: Vec<SessionDoc>,
    saved: SessionDoc,
    /// The epochs as last written beside their recordings.
    epochs: Vec<EpochDoc>,
    /// The file as last read or written; `None`: there was none.
    file: Option<Vec<u8>>,
    /// The recordings the project was told of.
    listed: BTreeSet<PathBuf>,
}

/// The bytes of the file at `path`; `None` when there is none.
fn read_if_there(path: &Path) -> Reply<Option<Vec<u8>>> {
    match std::fs::read(path) {
        Ok(bytes) => Ok(Some(bytes)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(io(path, e)),
    }
}

fn io(path: &Path, e: std::io::Error) -> RuntimeError {
    RuntimeError::Io(format!("{}: {e}", path.display()))
}

/// The session in the file `path`, empty when there is none.
fn read(path: &Path) -> Reply<(Option<Vec<u8>>, SessionDoc)> {
    let file = read_if_there(path)?;
    let doc = match &file {
        Some(bytes) => SessionDoc::from_json(&String::from_utf8_lossy(bytes))
            .map_err(|e| RuntimeError::Invalid(format!("{}: {e}", path.display())))?,
        None => SessionDoc::default(),
    };
    Ok((file, doc))
}

/// The recordings `doc` reads.
fn recordings(doc: &SessionDoc) -> BTreeSet<PathBuf> {
    let sources = doc.graph.nodes.iter().filter_map(|n| match &n.kind {
        NodeKind::Source { recording } => Some(recording.path.clone()),
        _ => None,
    });
    sources.collect()
}

/// What an edit made, by what it is: `{"view": "v2"}`; null for nothing.
fn made(before: &SessionDoc, after: &SessionDoc) -> Value {
    fn new<'a>(before: impl Iterator<Item = &'a String>, after: impl Iterator<Item = &'a String>) -> Vec<Value> {
        let had: BTreeSet<&String> = before.collect();
        after.filter(|id| !had.contains(id)).map(|id| json!(id)).collect()
    }
    let nodes = |doc: &'_ SessionDoc, what: fn(&NodeKind) -> bool| -> Vec<String> {
        doc.graph.nodes.iter().filter(|n| what(&n.kind)).map(|n| n.id.clone()).collect()
    };
    let mut found = Map::new();
    let kinds: [(&str, fn(&NodeKind) -> bool); 4] = [
        ("view", |k| matches!(k, NodeKind::View { .. })),
        ("step", |k| matches!(k, NodeKind::Op { .. } | NodeKind::Recipe { .. })),
        ("source", |k| matches!(k, NodeKind::Source { .. })),
        ("write", |k| matches!(k, NodeKind::Write {})),
    ];
    let mut tell = |what: &str, mut ids: Vec<Value>| match ids.len() {
        0 => {}
        1 => drop(found.insert(what.into(), ids.remove(0))),
        _ => drop(found.insert(format!("{what}s"), Value::Array(ids))),
    };
    for (what, is) in kinds {
        let (had, has) = (nodes(before, is), nodes(after, is));
        tell(what, new(had.iter(), has.iter()));
    }
    tell("epoch", new(before.epochs.iter().map(|e| &e.id), after.epochs.iter().map(|e| &e.id)));
    tell("event_set", new(before.event_sets.iter().map(|e| &e.id), after.event_sets.iter().map(|e| &e.id)));
    if found.is_empty() { Value::Null } else { Value::Object(found) }
}

/// The file of the session opened by `path`, and its project when `path` is a folder.
fn file_of(around: &Around, path: &Path) -> Reply<(PathBuf, Option<ProjectLayout>)> {
    let recording = || {
        RuntimeError::Invalid(format!(
            "{} is not a project's folder: open the session of the folder it is in, and add it there (open_view)",
            path.display()
        ))
    };
    if path.is_dir() {
        // The core's own folder is a project, also when a format reads it whole
        if *path != *around.folder && (sources::is_store(path) || around.recordings.reads(path).is_some()) {
            return Err(recording());
        }
        let project = ProjectLayout::new(path, APP);
        return Ok((project.session_file(), Some(project)));
    }
    if path.extension().is_some_and(|e| e == "json") {
        let of_project = path.parent().and_then(Path::file_name).is_some_and(|n| n.to_string_lossy() == ".dspk");
        if of_project {
            return Err(RuntimeError::Invalid(format!(
                "{} is a project's session: open it by the project's folder",
                path.display()
            )));
        }
        return Ok((path.to_path_buf(), None));
    }
    if path.exists() {
        return Err(recording());
    }
    Err(RuntimeError::NotFound(format!("{}: there is no folder here", path.display())))
}

impl SessionDocument {
    pub(super) fn open(around: &Around, path: &Path) -> Reply<Self> {
        let (at, project) = file_of(around, path)?;
        let (file, mut doc) = read(&at)?;
        take_saved(around, &SessionDoc::default(), &mut doc);
        Ok(Self {
            around: around.clone(),
            open: around.sessions.add(path, &at, &doc),
            project,
            before: Vec::new(),
            undone: Vec::new(),
            saved: doc.clone(),
            epochs: doc.epochs.clone(),
            doc,
            file,
            listed: BTreeSet::new(),
        })
    }

    /// Applies one edit to `doc`; what it made.
    fn edit(&self, doc: &mut SessionDoc, reach: Reach, edit: &Value) -> Reply<Value> {
        let command = SessionCommand::deserialize(edit)
            .map_err(|e| RuntimeError::Invalid(format!("not an edit of a session: {e}")))?;
        let (first, command) = self.around.placed(command, doc, reach)?;
        let before = doc.clone();
        for command in first.into_iter().chain([command]) {
            apply(doc, command).map_err(|e| RuntimeError::Invalid(e.to_string()))?;
        }
        self.around.check(&before, doc, reach)?;
        take_saved(&self.around, &before, doc);
        Ok(made(&before, doc))
    }

    /// Lists the session's recordings in their projects, each once.
    fn list(&mut self) {
        for path in recordings(&self.doc) {
            if self.listed.contains(&path) || !path.exists() {
                continue;
            }
            let bytes = std::fs::metadata(&path).map_or(0, |m| if m.is_dir() { 0 } else { m.len() });
            let data = DataFile { path: path.clone(), bytes, quick_sha256: None };
            match ProjectFile::record_data(&project_of(&path), data, MADE_BY) {
                Ok(_) => drop(self.listed.insert(path)),
                Err(e) => tracing::warn!("{} not listed in its project: {e}", path.display()),
            }
        }
    }

    /// Writes the epochs that changed beside their recordings. Those of a recording the session no
    /// longer names stay as they were written.
    fn write_epochs(&mut self) -> Reply<()> {
        let of = |all: &[EpochDoc], path: &Path| -> Vec<EpochDoc> {
            all.iter().filter(|e| e.recording == path).cloned().collect()
        };
        let used = recordings(&self.doc);
        let paths: BTreeSet<&PathBuf> = self.epochs.iter().chain(&self.doc.epochs).map(|e| &e.recording).collect();
        for path in paths {
            let now = of(&self.doc.epochs, path);
            if now == of(&self.epochs, path) || !path.exists() || (now.is_empty() && !used.contains(path)) {
                continue;
            }
            epochs::save(path, &now, home(&self.around, path)).map_err(failed)?;
        }
        self.epochs = self.doc.epochs.clone();
        Ok(())
    }
}

/// When the recording at `path` begins, in seconds of its file's session.
fn start_of(around: &Around, path: &Path) -> f64 {
    around.recordings.stored(path, "").map_or(0.0, |r| r.info().start_time.as_seconds_f64())
}

/// Where the epochs of the recording at `path` are kept.
fn home(around: &Around, path: &Path) -> epochs::Home {
    if made_by_dspk(path) {
        return epochs::Home::Nwb { start_sec: start_of(around, path) };
    }
    epochs::Home::Derived
}

/// Takes into `doc` what is saved with the recordings that `before` did not have: their epochs, the
/// spans their files hold, their event sets.
fn take_saved(around: &Around, before: &SessionDoc, doc: &mut SessionDoc) {
    let had = recordings(before);
    for path in recordings(doc).into_iter().filter(|path| !had.contains(path) && path.exists()) {
        let mut found = epochs::load(&path, home(around, &path)).unwrap_or_else(|e| {
            tracing::warn!("the epochs of {}: {e}", path.display());
            Vec::new()
        });
        if path.join("intervals").is_dir() {
            found.extend(epochs::of_file(&path, start_of(around, &path)));
        }
        let new = lacking(&doc.epochs, found);
        if !new.is_empty()
            && let Err(e) = apply(doc, SessionCommand::SetEpochs { epochs: new })
        {
            tracing::warn!("the epochs of {}: {e}", path.display());
        }
        for table in events::tables(&path) {
            if doc.event_sets.iter().any(|set| set.table == table) {
                continue;
            }
            let name = table.file_stem().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
            let set = EventSetDoc::new(path.clone(), name, table);
            if let Err(e) = apply(doc, SessionCommand::SetEventSet { set }) {
                tracing::warn!("the events of {}: {e}", path.display());
            }
        }
    }
}

/// `e`, of the edit `i` of `n`.
fn of_edit(e: RuntimeError, i: usize, n: usize) -> RuntimeError {
    let told =
        |why: String| if n == 1 { why } else { format!("edit {} of {n}: {why} (none of them was applied)", i + 1) };
    match e {
        RuntimeError::Invalid(why) => RuntimeError::Invalid(told(why)),
        RuntimeError::Forbidden(why) => RuntimeError::Forbidden(told(why)),
        RuntimeError::NotFound(why) => RuntimeError::NotFound(told(why)),
        RuntimeError::Io(why) => RuntimeError::Io(told(why)),
        other => other,
    }
}

impl Drop for SessionDocument {
    fn drop(&mut self) {
        self.around.sessions.remove(&self.open);
    }
}

impl Document for SessionDocument {
    fn body(&self) -> Reply<Value> {
        serde_json::to_value(&self.doc).map_err(|e| RuntimeError::Io(format!("the session as JSON: {e}")))
    }

    fn apply(&mut self, caller: &Caller, edits: &[Value]) -> Reply<Vec<Value>> {
        self.apply_by(caller, Reach::Everything, edits)
    }

    fn apply_by(&mut self, _: &Caller, reach: Reach, edits: &[Value]) -> Reply<Vec<Value>> {
        // On a copy: a refused edit leaves nothing of the ones before it
        let mut doc = self.doc.clone();
        let mut told = Vec::with_capacity(edits.len());
        for (i, edit) in edits.iter().enumerate() {
            told.push(self.edit(&mut doc, reach, edit).map_err(|e| of_edit(e, i, edits.len()))?);
        }
        if doc != self.doc {
            self.before.push(std::mem::replace(&mut self.doc, doc));
            if self.before.len() > UNDO_DEPTH {
                self.before.remove(0);
            }
            self.undone.clear();
            self.open.set(&self.doc);
        }
        Ok(told)
    }

    fn undo(&mut self) -> bool {
        let Some(doc) = self.before.pop() else { return false };
        self.undone.push(std::mem::replace(&mut self.doc, doc));
        self.open.set(&self.doc);
        true
    }

    fn redo(&mut self) -> bool {
        let Some(doc) = self.undone.pop() else { return false };
        self.before.push(std::mem::replace(&mut self.doc, doc));
        self.open.set(&self.doc);
        true
    }

    fn history(&self) -> (bool, bool) {
        (!self.before.is_empty(), !self.undone.is_empty())
    }

    fn unsaved(&self) -> bool {
        self.doc != self.saved
    }

    fn save(&mut self) -> Reply<()> {
        let path = self.open.file();
        match &self.project {
            Some(project) => project.ensure().map_err(|e| io(&project.app_dir(), e))?,
            None => {
                if let Some(dir) = path.parent() {
                    std::fs::create_dir_all(dir).map_err(|e| io(dir, e))?;
                }
            }
        }
        let text = self.doc.to_json().into_bytes();
        let tmp = path.with_extension("json.tmp");
        std::fs::write(&tmp, &text).map_err(|e| io(&tmp, e))?;
        // Looked at last, right before it is replaced. A file that is gone holds nothing to lose
        let found = read_if_there(path)?;
        if found.is_some() && found != self.file && found.as_ref() != Some(&text) {
            let _ = std::fs::remove_file(&tmp);
            return Err(RuntimeError::Conflict(format!(
                "{} was changed by something else since it was read. Nothing was saved, and the edits are still here: \
                 move that file away and save again to keep them, or discard them to go on from that file",
                path.display()
            )));
        }
        std::fs::rename(&tmp, path).map_err(|e| io(path, e))?;
        self.file = Some(text);
        // The epochs first: until they are written too, there is something to save
        self.write_epochs()?;
        self.saved = self.doc.clone();
        self.list();
        Ok(())
    }

    fn discard(&mut self) -> Reply<()> {
        let (file, mut doc) = read(self.open.file())?;
        take_saved(&self.around, &SessionDoc::default(), &mut doc);
        self.before.clear();
        self.undone.clear();
        self.epochs = doc.epochs.clone();
        self.saved = doc.clone();
        self.doc = doc;
        self.file = file;
        self.open.set(&self.doc);
        Ok(())
    }
}
