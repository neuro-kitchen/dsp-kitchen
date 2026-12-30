//! A core that shares one recording of its folder with clients, not the whole folder
//! ([`crate::Core::share_only`]): the recording, and what plugs made from it ([`Plug::made_from`]:
//! its sortings). Asked at every call, so a sorting made later is shared too.
//!
//! The one rule is given to both that look at a client's paths: kitchen's runtime, for what the
//! runtime API names (and by it the documents, runs and results), and [`crate::Asked`] with the
//! sessions, for what a call's own arguments name.

use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use kitchen_client::{Limit, Reach, Reply, RuntimeError};

use crate::plug::Plug;
use crate::recordings::Recordings;

/// What clients may name of the folder, once it is limited. Clones are the same one.
#[derive(Clone, Default)]
pub struct Shared(Arc<OnceLock<Limit>>);

impl Shared {
    pub(crate) fn set(&self, limit: Limit) {
        let _ = self.0.set(limit);
    }

    /// Whether `reach` may name `path` (whole, links followed).
    pub(crate) fn lets(&self, reach: Reach, path: &Path) -> bool {
        reach == Reach::Everything || self.0.get().is_none_or(|limit| limit(path))
    }

    /// `path`, unless `reach` may not name it.
    pub(crate) fn check(&self, reach: Reach, path: PathBuf) -> Reply<PathBuf> {
        if self.lets(reach, &path) {
            return Ok(path);
        }
        let name = path.file_name().unwrap_or(path.as_os_str()).to_string_lossy();
        Err(RuntimeError::Forbidden(format!("{name} is not shared here: one recording is, and what was made from it")))
    }
}

/// `recording` of `folder` (both canonical) and what `plugs` made from it, with all that is in them.
pub(crate) fn one_recording(
    folder: Arc<Path>,
    recording: PathBuf,
    plugs: Vec<Arc<dyn Plug>>,
    recordings: Arc<Recordings>,
) -> Limit {
    let made = move |path: &Path| {
        let plug = plugs.iter().find(|plug| plug.source(path).is_some())?;
        plug.made_from(path, &folder, &recordings)?.canonicalize().ok()
    };
    Arc::new(move |path: &Path| {
        // A store is shared with what is in it
        path.starts_with(&recording)
            || path.ancestors().any(|at| made(at).is_some_and(|from| from.starts_with(&recording)))
    })
}
