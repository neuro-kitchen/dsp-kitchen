//! Where a sorting's curation is worked on ([`Desk`]): the document `curation` of a runtime. On the
//! desktop it is the project's core, which whoever joins the app works in too; in a page, its
//! server's core. A page that picked files of the user's, and a sorting in a folder no core can be
//! made in, have a runtime of documents only ([`Alone`]).

use std::sync::Arc;

use dspk_app_api::platform::remote;
use dspk_electrophysiology::curation::alone::Alone;
use dspk_electrophysiology::curation::document::KIND;
use dspk_electrophysiology::curation::open::Curations;
use gpui_kit::BackgroundExecutor;
use kitchen_client::{Answer, Caller, DocInfo, Events, Reply, Request, Runtime, RuntimeError, Watched};
use serde_json::Value;

/// A runtime a curation is open in.
#[derive(Clone)]
pub enum Desk {
    /// In this program: called off the UI thread, where there is a disk to wait for.
    Here(Arc<dyn Runtime>, BackgroundExecutor),
    /// The page's server.
    Server,
}

impl Desk {
    pub async fn call(&self, caller: &Caller, request: Request) -> Reply<Answer> {
        match self {
            Self::Here(runtime, background) => {
                let (runtime, caller) = (runtime.clone(), caller.clone());
                here(background, move || runtime.call(&caller, request)).await
            }
            Self::Server => remote::core_call(caller.clone(), request).await,
        }
    }

    /// Opens the curation of the sorting at `path`, and follows it from there.
    pub async fn open(&self, caller: &Caller, path: String) -> Reply<(DocInfo, Events)> {
        let info = info_of(self.call(caller, Request::DocOpen { kind: KIND.into(), path }).await?)?;
        let watch = Watched { docs: vec![info.doc.clone()], ..Default::default() };
        let events = match self {
            Self::Here(runtime, background) => {
                let (runtime, caller) = (runtime.clone(), caller.clone());
                here(background, move || runtime.subscribe(&caller, watch)).await
            }
            Self::Server => remote::core_subscribe(caller.clone(), watch).await,
        };
        Ok((info, events?))
    }

    /// One of the calls `curation.*`.
    pub async fn method(&self, caller: &Caller, method: &str, body: Value) -> Reply<Value> {
        match self.call(caller, Request::AppCall { method: method.into(), body }).await? {
            Answer::AppAnswer { body } => Ok(body),
            other => Err(unexpected(&other)),
        }
    }
}

/// Runs `call` in the background. A page's main thread runs it itself: its documents are in memory, and
/// it may not wait for a lock another thread holds.
async fn here<T: Send + 'static>(background: &BackgroundExecutor, call: impl FnOnce() -> T + Send + 'static) -> T {
    if cfg!(target_family = "wasm") {
        return call();
    }
    background.spawn(async move { call() }).await
}

/// Where the document is, from an answer that says so.
pub fn info_of(answer: Answer) -> Reply<DocInfo> {
    match answer {
        Answer::Doc { state } => Ok(state.info),
        Answer::Applied { info, .. } => Ok(info),
        other => Err(unexpected(&other)),
    }
}

fn unexpected(answer: &Answer) -> RuntimeError {
    RuntimeError::Invalid(format!("unexpected answer {answer:?}"))
}

/// The open curations, the ones this program draws from. On the desktop they are spike sorting's part
/// of every core the app makes.
#[cfg(not(target_family = "wasm"))]
pub fn curations() -> Curations {
    use dspk_electrophysiology::plug::Synapse;
    static SYNAPSE: std::sync::OnceLock<Synapse> = std::sync::OnceLock::new();
    let synapse = SYNAPSE.get_or_init(|| {
        let synapse = Synapse::default();
        dspk_app_api::data::core::register(Arc::new(synapse.clone()));
        synapse
    });
    synapse.curations().clone()
}

#[cfg(target_family = "wasm")]
pub fn curations() -> Curations {
    static CURATIONS: std::sync::OnceLock<Curations> = std::sync::OnceLock::new();
    CURATIONS.get_or_init(Curations::default).clone()
}

/// The runtime of the sorting at `path` (blocking): the core of the open recording's project, else
/// of its own folder; `alone` where neither can be written.
#[cfg(not(target_family = "wasm"))]
pub fn runtime_of(
    path: &std::path::Path,
    recording: Option<std::path::PathBuf>,
    alone: Arc<Alone>,
) -> Arc<dyn Runtime> {
    use dspk_app_api::data::core;
    let recording = recording.filter(|r| r.exists());
    for data in recording.as_deref().into_iter().chain([path]) {
        match core::of(&core::folder_of(data)) {
            Ok(core) => return core.local().clone(),
            Err(e) => tracing::info!("no core for {}: {e}", data.display()),
        }
    }
    alone
}

#[cfg(target_family = "wasm")]
pub fn runtime_of(_: &std::path::Path, _: Option<std::path::PathBuf>, alone: Arc<Alone>) -> Arc<dyn Runtime> {
    alone
}
