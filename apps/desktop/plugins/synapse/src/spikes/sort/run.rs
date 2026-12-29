//! Running the chosen sorter on the active view (the raw recording for a sorter that
//! preprocesses itself), and showing a run.

use std::path::Path;

use dspk_session::session::ViewDoc;

use super::*;

/// The latest earlier run named as `base`: one the view lists, or a file beside it or beside the
/// recording.
fn earlier_run(view: &ViewDoc, base: &Path) -> Option<PathBuf> {
    #[cfg_attr(target_family = "wasm", allow(unused_mut))]
    let mut earlier: Vec<PathBuf> = runs_of(view).into_iter().filter(|r| sort::same_run(base, r)).collect();
    #[cfg(not(target_family = "wasm"))]
    for dir in [base.parent().map(PathBuf::from), view.recording.path.parent().map(PathBuf::from)]
        .into_iter()
        .flatten()
        .filter(|d| d.is_dir())
    {
        let on_disk: Vec<PathBuf> = std::fs::read_dir(&dir)
            .into_iter()
            .flatten()
            .flatten()
            .map(|e| e.path())
            .filter(|p| sort::same_run(base, p) && !earlier.contains(p))
            .collect();
        earlier.extend(on_disk);
    }
    earlier.into_iter().max_by_key(|p| sort::run_time(base, p).is_some())
}

impl SortingWorkspace {
    /// Runs the chosen sorter on the active view over the part asked for; the result is linked
    /// to the view and added to its runs.
    pub(super) fn run(&mut self, cx: &mut Context<Self>) {
        // A refusal is shown under the Run button (and in the status bar)
        let status = |w: &mut Self, text: String, cx: &mut Context<Self>| {
            w.run_error = Some(text.clone());
            w.store.update(cx, |s, cx| s.set_status(text, cx));
            cx.notify();
        };
        self.run_error = None;
        let Some(Ok(d)) = &self.described else { return };
        let Some((sorter, raw_input)) = d.sorters.get(self.sorter).map(|s| (s.name.clone(), s.raw_input)) else {
            return;
        };
        let Some(view) = self.store.read(cx).active_view().cloned() else { return };
        let (start, duration) = match self.part(cx) {
            Ok(p) => p,
            Err(e) => return status(self, e, cx),
        };
        let params: Vec<(String, String)> = match self
            .inputs
            .iter()
            .map(|p| p.checked(cx).map(|v| v.map(|v| (p.param.flag.clone(), v))))
            .collect::<Result<Vec<_>, _>>()
        {
            Ok(v) => v.into_iter().flatten().collect(),
            Err(e) => return status(self, e, cx),
        };
        // A sorter that preprocesses itself reads the recording as stored, never the view's output
        // (filtering twice); the others read what the view's processing writes
        let processed = !raw_input && view.ops.iter().any(|o| o.enabled);
        let probe = state(cx).map_or(0, |s| s.read(cx).probe);
        let part = match (start, duration) {
            (None, None) => "the whole recording".to_string(),
            (s, d) => format!(
                "{} s{}",
                s.unwrap_or(0.0),
                d.map(|d| format!(" + {d} s")).unwrap_or_else(|| " to the end".into())
            ),
        };
        // The same sorter over the same part already: ask before running it again (the new run is
        // kept beside it, named with the time it starts)
        let base = match remote::parse_uri(&view.recording.path) {
            Some((_, remote_path)) => {
                sort::remote_run_path(std::path::Path::new(&remote_path), &sorter, start, duration)
            }
            None => sort::run_path(&view.recording.path, &sorter, start, duration),
        };
        if !std::mem::take(&mut self.rerun) {
            if let Some(last) = earlier_run(&view, &base) {
                let when = sort::run_time(&base, &last);
                self.rerun_ask = Some((last, when));
                cx.notify();
                return;
            }
        }
        self.rerun_ask = None;
        let started = dspk_synapse::curation::unix_now();
        let id = view.id.clone();
        // What the run is asked to do, kept in its sorting when it is done (dspk-run.json)
        let record = self.run_record(&view, &sorter, started, (start, duration), processed, cx);
        // The result: its part's start recorded, then linked to the view (Explore, Curation follow)
        let done = move |s: &mut Store, path: PathBuf, cx: &mut Context<Store>| {
            if let Some(t) = start {
                if let Err(e) = write_start_sec(&path, t) {
                    s.set_status(format!("{}: {e}", dspk_session::paths::short_path(&path)), cx);
                }
            }
            #[cfg(not(target_family = "wasm"))]
            {
                let path = path.clone();
                let written = cx.background_spawn(async move { record.write_identified(&path) });
                cx.spawn(async move |_, cx| {
                    written.await;
                    cx.update(|cx| {
                        if let Some(st) = state(cx) {
                            st.update(cx, |s, cx| s.refresh_runs(cx));
                        }
                    });
                })
                .detach();
            }
            #[cfg(target_family = "wasm")]
            let _ = &record;
            let Some(v) = s.doc.view(&id).cloned() else { return };
            // Listed in project.dspk.json: opening the project finds it
            #[cfg(not(target_family = "wasm"))]
            dspk_app_api::data::jobs::record_result(&v.recording.path, &path, "sorting");
            let data = plugin_data(&v, Some(&path), Some(&path));
            let _ = s.execute(SessionCommand::SetPluginData { view: id.clone(), plugin: ID.into(), data }, cx);
        };

        // A recording on a server (dspk://): sorted there, the sorting fetched here
        if let Some((server, remote_path)) = remote::parse_uri(&view.recording.path) {
            if processed {
                return status(
                    self,
                    format!(
                        "{} has processing ops: on a server, sort the recording itself (turn its ops off); processing there comes later",
                        view.name
                    ),
                    cx,
                );
            }
            let Some(profile) = remote::profile_named(&server) else {
                return status(self, format!("No server named {server:?} in Settings"), cx);
            };
            // Named after the part, as local runs are, so runs of different parts do not collide
            let output = sort::stamped(
                &sort::remote_run_path(std::path::Path::new(&remote_path), &sorter, start, duration),
                started,
            )
            .to_string_lossy()
            .into_owned();
            let job = remote::wire::Configure {
                sorter: sorter.clone(),
                recording: remote_path,
                output,
                params: params.iter().map(|(flag, v)| (flag.trim_start_matches('-').to_string(), v.clone())).collect(),
                source: String::new(),
                probe: PROBES[probe].0.unwrap_or_default().to_string(),
                start_sec: start.unwrap_or(0.0),
                duration_sec: duration.unwrap_or(0.0),
            };
            let results = self.store.read(cx).session.results_dir();
            let label = format!("{sorter} on {} ({part}) on {}", view.name, profile.name);
            let node = view.id.clone();
            self.store.update(cx, |s, cx| {
                s.start_job_on(
                    [node],
                    label,
                    move |send| remote::remote_sort(profile, job, results, move |m| send(m)),
                    done,
                    cx,
                )
            });
            return;
        }

        let (recording, source) = if processed {
            let written = processed_path(&view.recording.path, &view.id);
            if !written.exists() {
                return status(
                    self,
                    format!(
                        "Write the processed recording of {} first (Pipeline or Explore → Processing → Write): sorters read files",
                        view.name
                    ),
                    cx,
                );
            }
            (written, None)
        } else {
            (view.recording.path.clone(), view.recording.source.clone())
        };
        let output = sort::stamped(&sort::run_path(&recording, &sorter, start, duration), started);
        // results/ is made the first time
        if let Some(dir) = output.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        let req = SortRequest {
            sorter: sorter.clone(),
            recording,
            source,
            probe: PROBES[probe].0.map(str::to_string),
            output,
            params,
            start_sec: start,
            duration_sec: duration,
        };
        let node = view.id.clone();
        self.store.update(cx, |s, cx| {
            s.start_job_on(
                [node],
                format!("{sorter} on {} ({part})", view.name),
                move |send| sort::sort(&req, move |m| send(m)),
                done,
                cx,
            )
        });
    }

    /// What a run of `sorter` on `view` is asked to do; `part`: its start and duration (s).
    fn run_record(
        &self,
        view: &ViewDoc,
        sorter: &str,
        started_unix: u64,
        part: (Option<f64>, Option<f64>),
        processed: bool,
        cx: &App,
    ) -> crate::run_record::RunRecord {
        let (start, duration) = part;
        let d = self.described.as_ref().and_then(|d| d.as_ref().ok());
        crate::run_record::RunRecord {
            started_unix,
            sorter: sorter.to_string(),
            programs_version: d.map(|d| d.version.clone()).unwrap_or_default(),
            programs: d.map(|d| d.programs.clone()).unwrap_or_default(),
            program: sort::locate(sorter),
            program_sha256: None,
            recording_id: None,
            recording: view.recording.path.clone(),
            source: view.recording.source.clone(),
            start_sec: start,
            duration_sec: duration,
            probe: PROBES[state(cx).map_or(0, |s| s.read(cx).probe)].1.to_string(),
            raw_input: !processed,
            device: self.store.read(cx).device.as_ref().map(|d| d.label.clone()).unwrap_or_default(),
            params: self
                .inputs
                .iter()
                .map(|p| {
                    let v = p.value(cx);
                    crate::run_record::ParamValue {
                        name: p.param.name.clone(),
                        changed: v.is_some(),
                        value: v.unwrap_or_else(|| p.param.default.clone()),
                        default: p.param.default.clone(),
                    }
                })
                .collect(),
        }
    }

    /// Shows run `path` (links it to the view; Explore, Curation and this follow).
    pub(super) fn show_run(&mut self, path: PathBuf, cx: &mut Context<Self>) {
        crate::spikes::runs::show(&self.store, path, cx);
    }
}
