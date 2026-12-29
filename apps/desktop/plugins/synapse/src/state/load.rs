//! Reading a sorting: from disk (with its curation log), from a browser page's files, or in
//! pieces from the server a page is served by.

use std::path::PathBuf;
use std::sync::Arc;

use gpui_kit::{AppContext as _, Context};

use super::{SynapseEvent, SynapseState};
use crate::curation::Curation;
use crate::sorting::SortingData;

impl SynapseState {
    /// Loads the sorting at `path` (and its curation log) in the background, once.
    pub fn load(&mut self, path: PathBuf, cx: &mut Context<Self>) {
        if self.sortings.contains_key(&path) || !self.loading.insert(path.clone()) {
            return;
        }
        // A page served by a server: the sorting is the server's
        if dspk_app_api::platform::remote::served() {
            self.load_served(path, cx);
            return;
        }
        let task = cx.background_spawn({
            let path = path.clone();
            async move { SortingData::load(&path).map(|d| (d, Curation::load(&path))) }
        });
        cx.spawn(async move |this, cx| {
            let result = task.await;
            let _ = this.update(cx, |s, cx| {
                s.loading.remove(&path);
                match result {
                    Ok((data, log)) => s.loaded(path, data, log, cx),
                    Err(e) => s.store.update(cx, |st, cx| st.set_status(format!("{e:#}"), cx)),
                }
                cx.notify();
            });
        })
        .detach();
    }

    /// A page served by a server: reads the sorting at `path` (under the server's data root) in
    /// pieces, with its curation log; the server computes its signal views and saves its log.
    pub fn load_served(&mut self, path: PathBuf, cx: &mut Context<Self>) {
        use dspk_electrophysiology::curation::service::{FilesCall, PLUGIN, READ_MAX, ReadCall, SortingFiles};
        let remote = path.to_string_lossy().replace('\\', "/");
        self.store.update(cx, |s, cx| s.set_status(format!("Reading {remote} from the server…"), cx));
        cx.spawn(async move |this, cx| {
            let call =
                |method: &'static str, body: Vec<u8>| dspk_app_api::platform::remote::plugin_call(PLUGIN, method, body);
            let read = async {
                let listed: SortingFiles = serde_json::from_slice(
                    &call("files", serde_json::to_vec(&FilesCall { path: remote.clone() })?).await?,
                )?;
                let mut files = Vec::with_capacity(listed.files.len());
                for (file, size) in listed.files {
                    let mut bytes = Vec::with_capacity(size as usize);
                    while (bytes.len() as u64) < size {
                        let piece = call(
                            "read",
                            serde_json::to_vec(&ReadCall {
                                path: remote.clone(),
                                file: file.clone(),
                                offset: bytes.len() as u64,
                                len: READ_MAX,
                            })?,
                        )
                        .await?;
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
                anyhow::Ok((files, log))
            };
            let read = read.await;
            let name = remote.rsplit('/').next().unwrap_or(&remote).to_string();
            let loaded = match read {
                Ok((files, log)) => cx
                    .background_executor()
                    .spawn(async move { SortingData::load_files(&name, files).map(|d| (d, log)) })
                    .await
                    .map_err(|e| anyhow::anyhow!("{e}")),
                Err(e) => Err(e),
            };
            let _ = this.update(cx, |s, cx| {
                s.loading.remove(&path);
                match loaded {
                    Ok((data, log)) => {
                        s.served.insert(path.clone());
                        s.loaded(path, data, Ok(log), cx);
                    }
                    Err(e) => s.store.update(cx, |st, cx| st.set_status(format!("{remote}: {e:#}"), cx)),
                }
            });
        })
        .detach();
    }

    /// A sorting read (from disk, or a browser page's files) under `path`, with its curation log.
    pub fn loaded(
        &mut self,
        path: PathBuf,
        data: SortingData,
        log: dspk_ops::base::DspResult<Curation>,
        cx: &mut Context<Self>,
    ) {
        let summary = data.summary();
        self.sortings.insert(path.clone(), Arc::new(data));
        match log {
            Ok(log) => {
                self.curations.insert(path.clone(), log);
            }
            Err(e) => self.store.update(cx, |st, cx| st.set_status(format!("Curation not applied: {e:#}"), cx)),
        }
        self.recurate(&path);
        // A sorting of another recording loads (its spike trains still show), and says so
        let mismatch = self.store.read(cx).sources().and_then(|s| {
            let e = s.default_entry();
            self.sortings.get(&path).and_then(|d| d.mismatch(e.channels, e.sample_rate.rate_hz()))
        });
        self.store.update(cx, |st, cx| {
            match &mismatch {
                Some(why) => st.set_status(format!("Sorting loaded: {summary}. Not from the open recording ({why}): waveforms and features need its own recording"), cx),
                None => st.set_status(format!("Sorting loaded: {summary}"), cx),
            }
            st.redraw(cx);
        });
        self.refresh_runs(cx);
        cx.emit(SynapseEvent::SortingLoaded(path));
        cx.notify();
    }
}
