//! The session as a document of the runtime (the kind `session`): the recordings of a project,
//! their views, each with its chain of steps, the epochs, the event sets, what plugs keep for a
//! view (its sorting). The app, an agent and a script send the same edits to the same one.
//!
//! - It is opened by its project's folder, and kept in `.dspk/session.json` there, in the form the
//!   app reads and writes ([`SessionDoc`]). A session kept elsewhere is opened by its `.json` file.
//! - An edit is a [`SessionCommand`]: checked against what it is about (the operation is there, its
//!   parameters are in range, a cutoff is below half the recording's rate), then applied.
//! - What only a screen has (the window scrolled to, a selection, open panels) is not in it.
//!
//! A program that draws reads the open ones from [`Sessions`], with no JSON in between.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};

use dspk_session::command::SessionCommand;
use dspk_session::session::SessionDoc;
use kitchen_client::{DocKind, Document, Kind, Reply};

use crate::limit::Shared;
use crate::offers::Offers;
use crate::recordings::Recordings;
use crate::schema_of;

mod check;
mod document;
#[cfg(test)]
mod tests;

use document::SessionDocument;

/// The kind's name in `doc.open`.
pub const KIND: &str = "session";

/// The sessions open now. Clones share them.
#[derive(Clone, Default)]
pub struct Sessions(Arc<Mutex<Vec<Arc<OpenSession>>>>);

/// An open session, as it is now.
pub struct OpenSession {
    path: PathBuf,
    file: PathBuf,
    now: Mutex<(Arc<SessionDoc>, u64)>,
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

impl Sessions {
    /// The open session of the folder (or `.json` file) `path`; `None` when no document has it open.
    pub fn get(&self, path: &Path) -> Option<Arc<OpenSession>> {
        lock(&self.0).iter().rev().find(|open| open.path == path).cloned()
    }

    fn add(&self, path: &Path, file: &Path, doc: &SessionDoc) -> Arc<OpenSession> {
        let now = Mutex::new((Arc::new(doc.clone()), 0));
        let open = Arc::new(OpenSession { path: path.to_path_buf(), file: file.to_path_buf(), now });
        lock(&self.0).push(open.clone());
        open
    }

    fn remove(&self, closed: &Arc<OpenSession>) {
        lock(&self.0).retain(|open| !Arc::ptr_eq(open, closed));
    }
}

impl OpenSession {
    /// The folder or file it was opened by.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// The file it is kept in.
    pub fn file(&self) -> &Path {
        &self.file
    }

    /// What it holds now.
    pub fn doc(&self) -> Arc<SessionDoc> {
        lock(&self.now).0.clone()
    }

    /// One more with every change since it was opened: what a program compares to know whether to
    /// draw again.
    pub fn change(&self) -> u64 {
        lock(&self.now).1
    }

    fn set(&self, doc: &SessionDoc) {
        let mut now = lock(&self.now);
        *now = (Arc::new(doc.clone()), now.1 + 1);
    }
}

/// What a session's edits are checked against.
#[derive(Clone)]
pub(crate) struct Around {
    /// The core's folder.
    pub folder: Arc<Path>,
    pub recordings: Arc<Recordings>,
    pub offers: Arc<Offers>,
    pub sessions: Sessions,
    /// What of the folder clients may name.
    pub shared: Shared,
}

/// The kind `session`.
pub(crate) struct SessionKind(pub Around);

impl Kind for SessionKind {
    fn describe(&self) -> DocKind {
        DocKind {
            kind: KIND.into(),
            summary: "The work on a project, opened by its folder (`.`): its recordings, their views and the steps \
                      each applies, epochs, event sets, the sorting of a view"
                .into(),
            edit: schema_of::<SessionCommand>(),
            body: schema_of::<SessionDoc>(),
        }
    }

    fn open(&self, path: &Path) -> Reply<Box<dyn Document>> {
        Ok(Box::new(SessionDocument::open(&self.0, path)?))
    }
}
