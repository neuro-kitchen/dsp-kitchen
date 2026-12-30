//! What a domain adds to the core ([`Plug`]), and who asks it ([`Asked`]).

use std::path::{Path, PathBuf};
use std::sync::Arc;

use dspk_session::session::SessionDoc;
use kitchen_client::{
    AppRun, Caller, Documents, Kind, Method, Reach, Reply, RuntimeError, for_clients, inside, new_for_clients,
};
use kitchen_contract::{Format, Type};
use serde_json::Value;

use crate::core::APP;
use crate::limit::Shared;
use crate::recordings::Recordings;
use crate::session::Sessions;

/// A domain's part of the core (spike sorting's: `dspk_electrophysiology::plug`).
pub trait Plug: Send + Sync {
    /// The kinds of document it has.
    fn kinds(&self) -> Vec<Arc<dyn Kind>> {
        Vec::new()
    }

    /// The calls it answers, described. Their names are its own: `curation.units`.
    fn methods(&self) -> Vec<Method> {
        Vec::new()
    }

    /// Answers one of its [`Self::methods`].
    ///
    /// # Errors
    ///
    /// Said so that whoever asked, an agent too, can do something about it.
    fn call(&self, asked: &Asked, method: &str, body: Value) -> Reply<Value> {
        let _ = (asked, body);
        Err(RuntimeError::NotFound(format!("no call {method} (see `methods`)")))
    }

    /// The run one of its [`Self::methods`] that says it starts one does ([`Method::starts_run`]):
    /// asked in place of [`Self::call`]. Refuses now what it can refuse now.
    ///
    /// # Errors
    ///
    /// As [`Self::call`].
    fn start(&self, asked: &Asked, method: &str, body: Value) -> Reply<AppRun> {
        let _ = (asked, body);
        Err(RuntimeError::NotFound(format!("no call {method} that starts a run (see `methods`)")))
    }

    /// The recording formats it reads, asked before the generic ones.
    fn formats(&self) -> &'static [&'static dyn dspk::io::Format] {
        &[]
    }

    /// The types of its own that [`Self::source`] tells of.
    fn types(&self) -> Vec<Type> {
        Vec::new()
    }

    /// What `path` is, when it is one of its files and not a recording (a sorting). From the path
    /// and small files only: this is asked for every file of the folder.
    fn source(&self, path: &Path) -> Option<(Type, Format)> {
        let _ = path;
        None
    }

    /// The recording in `folder` that a file [`Self::source`] knows was made from, when that is known
    /// and one of `recordings`' formats reads it. Clients of a core that shares that recording may
    /// name the file ([`crate::Core::share_only`]).
    fn made_from(&self, path: &Path, folder: &Path, recordings: &Recordings) -> Option<PathBuf> {
        let _ = (path, folder, recordings);
        None
    }

    /// The description of a file [`Self::source`] knew.
    fn describe(&self, path: &Path) -> Reply<Value> {
        Err(RuntimeError::Unsupported(format!("{}: nothing describes it", path.display())))
    }
}

/// Who makes a call, and the core it is made to.
pub struct Asked<'a> {
    /// The person, and through what.
    pub caller: &'a Caller,
    /// Whether this is a client, kept to the folder, or the core's own program.
    pub reach: Reach,
    /// The core's folder (absolute, links followed).
    pub folder: &'a Path,
    /// The open documents.
    pub documents: &'a Arc<Documents>,
    /// The recordings.
    pub recordings: &'a Arc<Recordings>,
    /// The open sessions.
    pub sessions: &'a Sessions,
    /// What of the folder clients may name.
    pub shared: &'a Shared,
}

impl Asked<'_> {
    /// Where `path` is, when the caller may name it: a relative one is in the folder; a client's
    /// is always, and never hidden; the program itself names any file its user chose.
    ///
    /// # Errors
    ///
    /// `forbidden` for a path that leads elsewhere, and for a client's that is not shared.
    pub fn path(&self, path: &Path) -> Reply<PathBuf> {
        allowed(self.folder, self.shared, self.reach, path)
    }

    /// [`Self::path`], for a file to write: a client writes new files only.
    ///
    /// # Errors
    ///
    /// As [`Self::path`], and `forbidden` for a client's that is there.
    pub fn new_path(&self, path: &Path) -> Reply<PathBuf> {
        match self.reach {
            Reach::Clients => self.shared.check(self.reach, new_for_clients(self.folder, APP, path)?),
            Reach::Everything => self.path(path),
        }
    }

    /// The files and folders under the core's folder that `wanted` says yes to, by path; hidden ones
    /// and links that lead out are left out, as in `sources`, and for a client those not shared.
    pub fn files(&self, wanted: impl Fn(&Path) -> bool) -> Vec<PathBuf> {
        let mut found = crate::sources::walk(self.folder, |path| wanted(path).then(|| path.to_path_buf()));
        found.retain(|path| self.shared.lets(self.reach, path));
        found.sort();
        found
    }

    /// `path` as callers name it: relative to the core's folder when it is in it.
    pub fn shown(&self, path: &Path) -> String {
        shown(self.folder, path)
    }

    /// What the open session `doc` holds now.
    ///
    /// # Errors
    ///
    /// As [`Self::document`], and `invalid` for a document of another kind.
    pub fn session(&self, doc: &str) -> Reply<Arc<SessionDoc>> {
        let session = self.sessions.get(&self.document(doc)?);
        let other = || RuntimeError::Invalid(format!("{doc} is not a session (doc_open with the kind `session`)"));
        session.map(|session| session.doc()).ok_or_else(other)
    }

    /// The file or folder of the open document `doc`.
    ///
    /// # Errors
    ///
    /// `not_found` for one that is not open, or that the caller may not name.
    pub fn document(&self, doc: &str) -> Reply<PathBuf> {
        self.documents.check(doc, self.reach)?;
        self.documents.path(doc)
    }
}

/// [`Asked::shown`], for `folder`.
pub(crate) fn shown(folder: &Path, path: &Path) -> String {
    path.strip_prefix(folder).unwrap_or(path).to_string_lossy().into_owned()
}

/// Whether `path` names a recording on a server (`dspk://<server>/<path>`).
pub(crate) fn on_a_server(path: &Path) -> bool {
    path.to_string_lossy().contains("://")
}

/// [`Asked::path`], for `reach` in `folder`, of which `shared` is for clients.
pub(crate) fn allowed(folder: &Path, shared: &Shared, reach: Reach, path: &Path) -> Reply<PathBuf> {
    match reach {
        _ if on_a_server(path) && reach == Reach::Clients => {
            Err(RuntimeError::Forbidden(format!("{} is on another server", path.display())))
        }
        Reach::Clients => shared.check(reach, for_clients(folder, APP, path)?),
        Reach::Everything if path.is_absolute() || on_a_server(path) => Ok(path.to_path_buf()),
        Reach::Everything => inside(folder, path),
    }
}
