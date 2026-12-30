//! Opening a sorting: from disk, in the core of its project; from a browser page's files; or from
//! the server a page is served by, which has the document while the page has the sorting's files.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use dspk_app_api::platform::remote;
use dspk_electrophysiology::curation::labels;
use gpui_kit::{AsyncApp, Context, WeakEntity};
use kitchen_client::{Caller, Events, Reply, Request};

use super::curation::caller;
use super::desk::{Desk, runtime_of};
use super::following::{Mirror, OpenSorting, log_of};
use super::{SynapseEvent, SynapseState};
use crate::curation::Curation;
use crate::sorting::SortingData;

/// A sorting opened, and what tells of its curation's changes.
type Opened = (OpenSorting, Option<Events>);

impl SynapseState {
    /// Opens the sorting at `path` with its curation in the background, once.
    pub fn load(&mut self, path: PathBuf, cx: &mut Context<Self>) {
        if self.open.contains_key(&path) || !self.loading.insert(path.clone()) {
            return;
        }
        // A page served by a server: the sorting is the server's
        if remote::served() {
            self.load_served(path, cx);
            return;
        }
        let (curations, alone) = (self.curations.clone(), self.alone.clone());
        let recording = self.recording(cx);
        cx.spawn(async move |this, cx| {
            let background = cx.background_executor().clone();
            let runtime = {
                let path = path.clone();
                background.spawn(async move { runtime_of(&path, recording, alone) }).await
            };
            let desk = Desk::Here(runtime, background.clone());
            let caller = caller();
            let begun = desk.open(&caller, path.to_string_lossy().into_owned()).await;
            let sorting = path.clone();
            // As its edits make it: computed here, off the UI thread
            let opened = match begun {
                Ok((info, events)) => {
                    let open = curations.get(&path).map(|open| open.now());
                    match open {
                        Some(now) => {
                            background
                                .spawn({
                                    let now = now.clone();
                                    async move { now.sorting() }
                                })
                                .await;
                            Ok(((OpenSorting::new(desk, caller, info, now), Some(events)), None))
                        }
                        None => Err(format!("{}: its curation closed as it was opened", path.display())),
                    }
                }
                // Its curation cannot be read: the sorting is still shown
                Err(why) => background
                    .spawn(async move { SortingData::load(&sorting) })
                    .await
                    .map(|data| {
                        let shown = Arc::new(labels::read(data));
                        let note = format!("Curation not opened, so nothing can be edited: {why}");
                        ((OpenSorting::uncurated(caller, shown), None), Some(note))
                    })
                    .map_err(|e| format!("{e:#}")),
            };
            finish(&this, path, opened, |_, _| {}, cx);
        })
        .detach();
    }

    /// Opens a sorting a browser page read from files the user picked, as `path` (one opened as that
    /// before is let go, its edits too), then `then`, once it is.
    pub fn hand(
        &mut self,
        path: PathBuf,
        data: SortingData,
        then: impl FnOnce(&mut Self, &mut Context<Self>) + 'static,
        cx: &mut Context<Self>,
    ) {
        let old = self.open.remove(&path);
        let (curations, alone) = (self.curations.clone(), self.alone.clone());
        cx.spawn(async move |this, cx| {
            let desk = Desk::Here(alone, cx.background_executor().clone());
            if let Some(old) = old {
                let doc = old.info.doc;
                let _ = desk.call(&old.caller, Request::DocDiscard { doc: doc.clone() }).await;
                let _ = desk.call(&old.caller, Request::DocClose { doc }).await;
            }
            curations.hand(&path, Arc::new(labels::read(data)), Curation::default());
            let opened = handed(&curations, desk, &path).await.map(|o| (o, None)).map_err(|e| e.to_string());
            finish(&this, path, opened, then, cx);
        })
        .detach();
    }

    /// A page served by a server: reads the sorting at `path` (under the server's data root) in
    /// pieces, and follows its curation, open in the server's core. A server without one gives the
    /// curation file with the rest; the page then edits here, and has the server save the log.
    pub fn load_served(&mut self, path: PathBuf, cx: &mut Context<Self>) {
        let remote = path.to_string_lossy().replace('\\', "/");
        self.store.update(cx, |s, cx| s.set_status(format!("Reading {remote} from the server…"), cx));
        let (curations, alone) = (self.curations.clone(), self.alone.clone());
        cx.spawn(async move |this, cx| {
            let background = cx.background_executor().clone();
            let opened = async {
                let (files, log) = read_served(&remote).await?;
                let name = remote.rsplit('/').next().unwrap_or(&remote).to_string();
                let data =
                    background.spawn(async move { SortingData::load_files(&name, files).map(labels::read) }).await;
                let base = Arc::new(data.map_err(|e| anyhow::anyhow!("{e}"))?);
                if remote::has_core() {
                    let caller = caller();
                    let followed = async {
                        let desk = Desk::Server;
                        let (info, events) = desk.open(&caller, remote.clone()).await?;
                        let log = log_of(&desk, &caller, &info.doc).await?;
                        let following = curations.follow(&path, base.clone(), &log);
                        Reply::Ok((desk, info, events, following))
                    };
                    match followed.await {
                        Ok((desk, info, events, following)) => {
                            let now = curations
                                .get(&path)
                                .map(|open| open.now())
                                .ok_or_else(|| anyhow::anyhow!("its curation closed as it was opened"))?;
                            let work = now.clone();
                            background.spawn(async move { work.sorting() }).await;
                            let mirror = Mirror::new(following, info.revision);
                            let open = OpenSorting::new(desk, caller, info, now).with_mirror(Some(mirror));
                            return Ok(((open, Some(events)), None));
                        }
                        Err(e) => tracing::warn!("{remote}: the server's curation did not open: {e}"),
                    }
                }
                curations.hand(&path, base, log);
                let desk = Desk::Here(alone, background.clone());
                let open = handed(&curations, desk, &path).await.map_err(|e| anyhow::anyhow!("{e}"))?;
                anyhow::Ok((open, None))
            };
            let opened = opened.await.map_err(|e| format!("{remote}: {e:#}"));
            finish(&this, path, opened, |_, _| {}, cx);
        })
        .detach();
    }

    /// Shows a sorting opened under `path`; `note`: what is said of it instead of its summary.
    fn opened(&mut self, path: PathBuf, (open, events): Opened, note: Option<String>, cx: &mut Context<Self>) {
        let data = open.shown.clone();
        self.open.insert(path.clone(), open);
        if let Some(events) = events {
            self.listen(&path, events, cx);
            // What was edited since it was opened
            self.draw(&path, cx);
        }
        let summary = data.summary();
        // A sorting of another recording loads (its spike trains still show), and says so
        let mismatch = self.store.read(cx).sources().and_then(|s| {
            let e = s.default_entry();
            data.mismatch(e.channels, e.sample_rate.rate_hz())
        });
        self.store.update(cx, |st, cx| {
            match (&note, &mismatch) {
                (Some(note), _) => st.set_status(note.clone(), cx),
                (None, Some(why)) => st.set_status(format!("Sorting loaded: {summary}. Not from the open recording ({why}): waveforms and features need its own recording"), cx),
                (None, None) => st.set_status(format!("Sorting loaded: {summary}"), cx),
            }
            st.redraw(cx);
        });
        self.refresh_runs(cx);
        cx.emit(SynapseEvent::SortingLoaded(path));
        cx.notify();
    }
}

/// Shows what was opened (`then` runs before anybody hears of it), or says why it was not.
fn finish(
    state: &WeakEntity<SynapseState>,
    path: PathBuf,
    opened: Result<(Opened, Option<String>), String>,
    then: impl FnOnce(&mut SynapseState, &mut Context<SynapseState>),
    cx: &mut AsyncApp,
) {
    let _ = state.update(cx, |s, cx| {
        s.loading.remove(&path);
        match opened {
            Ok((opened, note)) => {
                s.opened(path, opened, note, cx);
                then(s, cx);
            }
            Err(e) => {
                s.store.update(cx, |st, cx| st.set_status(e, cx));
                cx.notify();
            }
        }
    });
}

/// The sorting handed over as `path`, opened in `desk` (documents only: [`SynapseState::hand`]).
async fn handed(
    curations: &dspk_electrophysiology::curation::open::Curations,
    desk: Desk,
    path: &Path,
) -> Reply<Opened> {
    let caller: Caller = caller();
    let (info, events) = desk.open(&caller, path.to_string_lossy().into_owned()).await?;
    let now = curations
        .get(path)
        .map(|open| open.now())
        .ok_or_else(|| kitchen_client::RuntimeError::NotFound("its curation closed as it was opened".into()))?;
    if let Desk::Here(_, background) = &desk {
        let work = now.clone();
        background.spawn(async move { work.sorting() }).await;
    }
    Ok((OpenSorting::new(desk, caller, info, now), Some(events)))
}

/// The files of the sorting at `remote` on the page's server, and the curation log among them.
async fn read_served(remote: &str) -> anyhow::Result<(Vec<(String, Vec<u8>)>, Curation)> {
    use dspk_electrophysiology::curation::service::{FilesCall, PLUGIN, READ_MAX, ReadCall, SortingFiles};
    let call = |method: &'static str, body: Vec<u8>| remote::plugin_call(PLUGIN, method, body);
    let listed: SortingFiles =
        serde_json::from_slice(&call("files", serde_json::to_vec(&FilesCall { path: remote.to_string() })?).await?)?;
    let mut files = Vec::with_capacity(listed.files.len());
    for (file, size) in listed.files {
        let mut bytes = Vec::with_capacity(size as usize);
        while (bytes.len() as u64) < size {
            let ask =
                ReadCall { path: remote.to_string(), file: file.clone(), offset: bytes.len() as u64, len: READ_MAX };
            let piece = call("read", serde_json::to_vec(&ask)?).await?;
            if piece.is_empty() {
                break;
            }
            bytes.extend_from_slice(&piece);
        }
        files.push((file, bytes));
    }
    // Its curation log, saved on the server inside the store
    let log = files
        .iter()
        .find(|(f, _)| f == dspk_synapse::curation::CURATION_FILE)
        .and_then(|(_, b)| serde_json::from_slice::<dspk_synapse::curation::CurationFile>(b).ok())
        .map(Curation::from_file)
        .unwrap_or_default();
    Ok((files, log))
}
