//! [`Core`]: kitchen's runtime over a folder, answered by dspk and the plugs registered to it.

use std::path::Path;
use std::sync::Arc;

use dspk::io::Format;
use dspk_pipeline::script_info::ScriptInfo;
use dspk_session::catalog;
use dspk_session::recipe::RecipeDoc;
use kitchen_client::{
    AppRun, Caller, Cancel, Documents, Job, Kind, Local, Method, Overview, Produced, Reach, Reply, Runner,
    RuntimeError, SourceEntry, SourceView, TellOverview, Viewed, inside,
};
use kitchen_contract::Catalog;
use serde_json::Value;

use crate::limit::{Shared, one_recording};
use crate::offers::Offers;
use crate::plug::{Asked, Plug};
use crate::recordings::Recordings;
use crate::session::{Around, SessionKind, Sessions};
use crate::views::{self, Views};
use crate::{runs, sources, versions};

/// The app's name in kitchen: its store is `.dspk/` in the folder.
pub const APP: &str = "dspk";

/// Threads that run ops: one, so one job at a time uses the GPU.
const WORKERS: usize = 1;

/// The work on one folder. Clones are the same core.
#[derive(Clone)]
pub struct Core {
    local: Arc<Local>,
    dspk: Arc<Dspk>,
    folder: Arc<Path>,
}

impl Core {
    /// The core of `folder`, with `plugs`. Makes `.dspk/` in the folder, kitchen's store.
    ///
    /// # Errors
    ///
    /// `io` for a folder that is not there or cannot be written, `invalid` for two plugs with a
    /// call of the same name.
    pub fn new(folder: &Path, plugs: Vec<Arc<dyn Plug>>) -> Reply<Self> {
        let folder: Arc<Path> = folder
            .canonicalize()
            .ok()
            .filter(|f| f.is_dir())
            .ok_or_else(|| RuntimeError::Io(format!("{} is not a folder", folder.display())))?
            .into();
        let mut methods: Vec<(Method, Option<Arc<dyn Plug>>)> =
            [runs::methods(), views::methods(), versions::methods()].into_iter().flatten().map(|m| (m, None)).collect();
        for plug in &plugs {
            for method in plug.methods() {
                if methods.iter().any(|(m, _)| m.name == method.name) {
                    return Err(RuntimeError::Invalid(format!("there are two calls {}", method.name)));
                }
                methods.push((method, Some(plug.clone())));
            }
        }
        // A plug may list the generic ones too, where its own order needs them: each once
        let mut formats: Vec<&'static dyn Format> = Vec::new();
        for format in plugs.iter().flat_map(|p| p.formats()).chain(dspk::io::formats()) {
            if !formats.iter().any(|f| f.name() == format.name()) {
                formats.push(*format);
            }
        }
        let recordings = Recordings::new(formats);
        let (offers, sessions, shared) = (Offers::of(&folder), Sessions::default(), Shared::default());
        let around = Around {
            folder: folder.clone(),
            recordings: recordings.clone(),
            offers: offers.clone(),
            sessions: sessions.clone(),
            shared: shared.clone(),
        };
        let kinds = std::iter::once(Arc::new(SessionKind(around)) as Arc<dyn Kind>);
        let documents = Arc::new(Documents::new(kinds.chain(plugs.iter().flat_map(|p| p.kinds()))));
        let mut types = catalog::types();
        for ty in plugs.iter().flat_map(|p| p.types()) {
            if !types.contains(&ty) {
                types.push(ty);
            }
        }
        let mut ops = Catalog::new(types);
        for op in catalog::kitchen_catalog(&offers.scripts(), &offers.recipes()).all() {
            ops.add(op.clone()).map_err(RuntimeError::Invalid)?;
        }
        let views = Views::of(recordings.clone());
        let dspk = Arc::new(Dspk {
            plugs,
            methods,
            documents: documents.clone(),
            recordings,
            offers,
            sessions,
            shared,
            views,
        });
        let local = Local::new(APP, ops, &folder, dspk.clone(), WORKERS)?.with_documents(documents);
        Ok(Self { local: Arc::new(local), dspk, folder })
    }

    /// Shares with clients `recording` alone, a file or folder of this core's folder, and what the
    /// plugs know was made from it (its sortings, those made later too): they can name nothing else
    /// in the folder. The program itself still can. Given before a client is let in.
    ///
    /// # Errors
    ///
    /// `forbidden` for a recording outside the folder, `conflict` when one is shared alone already.
    pub fn share_only(&self, recording: &Path) -> Reply<()> {
        let recording = inside(&self.folder, recording)?;
        let limit = one_recording(self.folder.clone(), recording, self.dspk.plugs.clone(), self.recordings().clone());
        self.local.limit_clients(limit.clone())?;
        self.dspk.shared.set(limit);
        Ok(())
    }

    /// What a plug is given with a call of `caller`.
    pub fn asked<'a>(&'a self, caller: &'a Caller, reach: Reach) -> Asked<'a> {
        self.dspk.asked(caller, reach, &self.folder)
    }

    /// The runtime: every call goes through it, the program's own too
    /// ([`kitchen_client::Runtime`]).
    pub fn local(&self) -> &Arc<Local> {
        &self.local
    }

    /// The documents open now.
    pub fn documents(&self) -> &Arc<Documents> {
        &self.dspk.documents
    }

    /// The recordings.
    pub fn recordings(&self) -> &Arc<Recordings> {
        &self.dspk.recordings
    }

    /// What a screen shows of the recordings, for the program that draws it.
    pub fn views(&self) -> &Views {
        &self.dspk.views
    }

    /// The sessions open now, for the program that draws them.
    pub fn sessions(&self) -> &Sessions {
        &self.dspk.sessions
    }

    /// The scripts and recipes that are operations here.
    pub fn offers(&self) -> &Arc<Offers> {
        &self.dspk.offers
    }

    /// Adds `scripts` and `recipes` to the operations: those the program finds elsewhere than in the
    /// folder (its user's), one saved just now. Each takes the place of the one of its path or name.
    ///
    /// # Errors
    ///
    /// `invalid` for one that cannot be described as an operation.
    pub fn offer(&self, scripts: Vec<ScriptInfo>, recipes: Vec<RecipeDoc>) -> Reply<()> {
        for script in scripts.iter().filter(|s| s.usable()) {
            self.local.add_op(catalog::script_op(script))?;
        }
        for recipe in &recipes {
            self.local.add_op(catalog::recipe_op(recipe))?;
        }
        self.dspk.offers.add(scripts, recipes);
        Ok(())
    }

    /// The folder: absolute, links followed.
    pub fn folder(&self) -> &Path {
        &self.folder
    }
}

/// What the runtime hands over to: the plugs and the recordings.
struct Dspk {
    plugs: Vec<Arc<dyn Plug>>,
    /// Every call, and whose it is (`None`: the core's own).
    methods: Vec<(Method, Option<Arc<dyn Plug>>)>,
    documents: Arc<Documents>,
    recordings: Arc<Recordings>,
    offers: Arc<Offers>,
    sessions: Sessions,
    shared: Shared,
    views: Views,
}

impl Dspk {
    fn asked<'a>(&'a self, caller: &'a Caller, reach: Reach, folder: &'a Path) -> Asked<'a> {
        Asked {
            caller,
            reach,
            folder,
            documents: &self.documents,
            recordings: &self.recordings,
            sessions: &self.sessions,
            shared: &self.shared,
        }
    }

    /// Whose call `method` is.
    fn of(&self, method: &str) -> Reply<Option<&Arc<dyn Plug>>> {
        let found = self.methods.iter().find(|(m, _)| m.name == method);
        found
            .map(|(_, plug)| plug.as_ref())
            .ok_or_else(|| RuntimeError::NotFound(format!("no call {method} (see `methods`)")))
    }
}

impl Runner for Dspk {
    fn run(&self, job: &Job, cancel: &Cancel, progress: &mut dyn FnMut(usize, usize)) -> Result<Vec<Produced>, String> {
        runs::run(job, &self.recordings, &self.offers, cancel, progress)
    }

    fn sources(&self, folder: &Path) -> Result<Vec<SourceEntry>, RuntimeError> {
        sources::list(folder, &self.plugs, &self.recordings)
    }

    fn describe(&self, path: &Path) -> Result<Value, RuntimeError> {
        match self.plugs.iter().find(|p| p.source(path).is_some()) {
            Some(plug) => plug.describe(path),
            None => sources::describe(path, &self.recordings),
        }
    }

    /// Channels by samples of the signal `array` (its default for `""`), in its unit.
    fn source_range(
        &self,
        path: &Path,
        array: &str,
        start: &[u64],
        size: &[u64],
    ) -> Result<(String, Vec<u8>), RuntimeError> {
        sources::range(path, array, start, size, &self.recordings)
    }

    fn views(&self) -> bool {
        true
    }

    fn source_view(&self, path: &Path, view: &SourceView, cancel: &Cancel) -> Result<Viewed, RuntimeError> {
        self.views.answer(path, view, cancel)
    }

    fn watch_overview(&self, path: &Path, overview: &Overview, tell: TellOverview) -> Result<(), RuntimeError> {
        self.views.watch(path, overview, tell)
    }

    fn methods(&self) -> Vec<Method> {
        self.methods.iter().map(|(method, _)| method.clone()).collect()
    }

    fn app_call_by(
        &self,
        caller: &Caller,
        reach: Reach,
        folder: &Path,
        method: &str,
        body: Value,
    ) -> Result<Value, RuntimeError> {
        let asked = self.asked(caller, reach, folder);
        match self.of(method)? {
            Some(plug) => plug.call(&asked, method, body),
            // The core's own that start no run
            None if method == versions::UPDATES => versions::call(&asked, body),
            None => views::call(&asked, method, body),
        }
    }

    fn starts_run(&self, method: &str) -> bool {
        self.methods.iter().any(|(m, _)| m.name == method && m.starts_run)
    }

    fn app_start(
        &self,
        caller: &Caller,
        reach: Reach,
        folder: &Path,
        method: &str,
        body: Value,
    ) -> Result<AppRun, RuntimeError> {
        let asked = self.asked(caller, reach, folder);
        match self.of(method)? {
            Some(plug) => plug.start(&asked, method, body),
            None if method == versions::COMPARE => versions::start(&asked, body),
            None => runs::start(&asked, method, body),
        }
    }
}
