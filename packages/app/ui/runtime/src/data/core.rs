//! The core the app works in ([`dspk_core::Core`]): one for the open project's folder, with the
//! parts its plugins registered ([`register`]). Everybody who works on the project through the app
//! does so in it: the screens, and the programs that join the app (`dspk_stream::shared`).
//!
//! A core is made the first time its folder is asked for ([`of`], off the UI thread) and stays while
//! it is the open project's or a document in it is open: another project's unsaved edits are kept
//! until they are saved or thrown away.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};

use dspk_core::{Core, Plug};
/// What a core is called through.
pub use kitchen_client::Runtime;
use kitchen_client::{Reach, Reply};

#[derive(Default)]
struct Cores {
    plugs: Vec<Arc<dyn Plug>>,
    /// The open project's last.
    open: Vec<Core>,
}

static CORES: Mutex<Cores> = Mutex::new(Cores { plugs: Vec::new(), open: Vec::new() });
/// Held while a core is made, so that two who ask at once get the same; [`CORES`] is not, for the
/// UI thread reads it.
static MAKING: Mutex<()> = Mutex::new(());

fn cores() -> MutexGuard<'static, Cores> {
    CORES.lock().unwrap_or_else(|e| e.into_inner())
}

/// Adds `plug` to every core made from now on (a plugin does when it is installed).
pub fn register(plug: Arc<dyn Plug>) {
    cores().plugs.push(plug);
}

/// The core of `folder`, now the open project's. Blocking: its store is opened.
///
/// # Errors
///
/// `io` for a folder that is not there or cannot be written.
pub fn of(folder: &Path) -> Reply<Core> {
    let _making = MAKING.lock().unwrap_or_else(|e| e.into_inner());
    let path = folder.canonicalize().unwrap_or_else(|_| folder.to_path_buf());
    let (plugs, there) = {
        let cores = cores();
        (cores.plugs.clone(), cores.open.iter().find(|c| c.folder() == path).cloned())
    };
    let core = match there {
        Some(core) => core,
        None => Core::new(&path, plugs)?,
    };
    let mut cores = cores();
    let mut left = std::mem::take(&mut cores.open);
    left.retain(|c| c.folder() != path && !c.documents().docs(Reach::Everything).is_empty());
    left.push(core.clone());
    cores.open = left;
    Ok(core)
}

/// The open project's core, once something asked for it.
pub fn current() -> Option<Core> {
    cores().open.last().cloned()
}

/// Every core there is: the open project's, and those with a document open.
pub fn all() -> Vec<Core> {
    cores().open.clone()
}

/// The folder `data` (a recording or a sorting) is worked on in: its project.
pub fn folder_of(data: &Path) -> PathBuf {
    kitchen_services::project::ProjectLayout::of_data(data, dspk_core::APP).root
}

/// The project open in the app, as what follows it (agents that may join, the side panels) compares
/// it: whose core is asked for only when it is another.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Project {
    /// The open recording's.
    Recording(PathBuf),
    /// The folder worked in without one: a sorting opened on its own.
    Folder(PathBuf),
}

impl Project {
    /// That of the open `recording`, else the [`current`] one; `None`: nothing is open, or it is on a
    /// server, whose project is the server's.
    pub fn open(recording: Option<&Path>) -> Option<Self> {
        Self::of_recording_or(recording, || current().map(|core| core.folder().to_path_buf()))
    }

    fn of_recording_or(recording: Option<&Path>, current: impl FnOnce() -> Option<PathBuf>) -> Option<Self> {
        match recording {
            Some(path) => super::remote::parse_uri(path).is_none().then(|| Self::Recording(path.to_path_buf())),
            None => current().map(Self::Folder),
        }
    }

    /// Its core. Blocking, as [`of`].
    ///
    /// # Errors
    ///
    /// As [`of`].
    pub fn core(&self) -> Reply<Core> {
        match self {
            Self::Recording(path) => of(&folder_of(path)),
            Self::Folder(folder) => of(folder),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kitchen_client::{Caller, DocKind, Document, Kind, RuntimeError};
    use serde_json::{Value, json};

    struct Notes;
    struct Note(bool);

    impl Plug for Notes {
        fn kinds(&self) -> Vec<Arc<dyn Kind>> {
            vec![Arc::new(Self)]
        }
    }

    impl Kind for Notes {
        fn describe(&self) -> DocKind {
            DocKind { kind: "note".into(), summary: "A note".into(), edit: json!({}), body: json!({}) }
        }

        fn open(&self, _: &Path) -> Reply<Box<dyn Document>> {
            Ok(Box::new(Note(false)))
        }
    }

    impl Document for Note {
        fn body(&self) -> Reply<Value> {
            Ok(json!(self.0))
        }

        fn apply(&mut self, _: &Caller, edits: &[Value]) -> Reply<Vec<Value>> {
            self.0 = true;
            Ok(edits.to_vec())
        }

        fn undo(&mut self) -> bool {
            std::mem::take(&mut self.0)
        }

        fn redo(&mut self) -> bool {
            false
        }

        fn history(&self) -> (bool, bool) {
            (self.0, false)
        }

        fn unsaved(&self) -> bool {
            self.0
        }

        fn save(&mut self) -> Reply<()> {
            Err(RuntimeError::Io("nowhere".into()))
        }

        fn discard(&mut self) -> Reply<()> {
            self.0 = false;
            Ok(())
        }
    }

    #[test]
    fn a_servers_recording_has_no_project_here() {
        let folder = || Some(PathBuf::from("/data/day1"));
        let recording = Path::new("/data/day1/rec.bin");
        assert_eq!(Project::of_recording_or(Some(recording), folder), Some(Project::Recording(recording.into())));
        assert_eq!(Project::of_recording_or(None, folder), Some(Project::Folder("/data/day1".into())));
        let theirs = crate::data::remote::uri("rig", "day1/rec.bin");
        assert_eq!(Project::of_recording_or(Some(&theirs), folder), None);
    }

    /// One test: the cores are the program's.
    #[test]
    fn a_project_has_one_core_and_one_left_with_unsaved_edits_stays() {
        let dir = std::env::temp_dir().join(format!("dspk-cores-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let folder = |name: &str| {
            let folder = dir.join(name);
            std::fs::create_dir_all(&folder).unwrap();
            folder
        };
        let (a, b, c) = (folder("a"), folder("b"), folder("c"));
        register(Arc::new(Notes));
        let first = of(&a).unwrap();
        assert!(Arc::ptr_eq(first.local(), of(&a).unwrap().local()), "the same one");
        let me = Caller::new("Ana", "app");
        let doc = first.local().open_doc(&me, "note", "x").unwrap().info.doc;
        first.local().apply_edits(&me, &doc, vec![json!(1)], None).unwrap();
        first.local().close_doc(&me, &doc).unwrap();
        of(&b).unwrap();
        of(&c).unwrap();
        let folders = || all().iter().map(|c| c.folder().to_path_buf()).collect::<Vec<_>>();
        assert_eq!(folders(), [a.canonicalize().unwrap(), c.canonicalize().unwrap()], "b had nothing open");
        assert_eq!(current().unwrap().folder(), c.canonicalize().unwrap());
        first.local().discard_doc(&me, &doc).unwrap();
        of(&c).unwrap();
        assert_eq!(folders(), [c.canonicalize().unwrap()]);
        assert!(of(&dir.join("missing")).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
