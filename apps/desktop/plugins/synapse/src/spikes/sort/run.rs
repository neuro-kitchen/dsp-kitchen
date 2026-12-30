//! Running the chosen sorter on the active view (the raw recording for a sorter that
//! preprocesses itself), and showing a run.

use std::path::Path;

#[cfg(not(target_family = "wasm"))]
use dspk_app_api::data::store::RunStart;
use dspk_electrophysiology::sorting::record::RunRecord;
use dspk_electrophysiology::sorting::{Parameter, SortInput, SortRequest, names};
use dspk_session::session::ViewDoc;

use super::*;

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
        let started = dspk_synapse::curation::unix_now();
        let request = match self.request(&view, &sorter, raw_input, started, cx) {
            Ok(r) => r,
            Err(e) => return status(self, e, cx),
        };
        let (start, duration) = (request.start_sec, request.duration_sec);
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
            Some((_, remote_path)) => names::remote_run_path(Path::new(&remote_path), &sorter, start, duration),
            // Named after what it reads: the recording, or its processed copy
            None => names::run_path(request.reads().0, &sorter, start, duration),
        };
        if !std::mem::take(&mut self.rerun) {
            if let Some(last) = names::earlier_run(runs_of(&view), &view.recording.path, &base) {
                let when = names::run_time(&base, &last);
                self.rerun_ask = Some((last, when));
                cx.notify();
                return;
            }
        }
        self.rerun_ask = None;
        let id = view.id.clone();
        // What the run is asked to do, kept in its sorting when it is done (dspk-run.json)
        let device = self.store.read(cx).device.as_ref().map(|d| d.label.clone()).unwrap_or_default();
        let Some(Ok(described)) = &self.described else { return };
        let record = RunRecord::of(&request, described, started, device);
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

        let label = format!("{sorter} on {} ({part})", view.name);
        // A recording on a server (dspk://): sorted there, the sorting fetched here
        if let Some((server, remote_path)) = remote::parse_uri(&view.recording.path) {
            if request.input != SortInput::Raw {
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
            let job = remote::wire::Configure {
                sorter: request.sorter,
                recording: remote_path,
                output: request.output.to_string_lossy().into_owned(),
                params: request.parameters.into_iter().map(|p| (p.flag, p.value)).collect(),
                source: request.source.unwrap_or_default(),
                probe: request.probe.unwrap_or_default(),
                start_sec: start.unwrap_or(0.0),
                duration_sec: duration.unwrap_or(0.0),
            };
            let results = self.store.read(cx).session.results_dir();
            let label = format!("{label} on {}", profile.name);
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

        if let SortInput::Processed(written) = &request.input
            && !written.exists()
        {
            return status(
                self,
                format!(
                    "Write the processed recording of {} first (Pipeline or Explore → Processing → Write): sorters read files",
                    view.name
                ),
                cx,
            );
        }
        // The project's core sorts it, links the sorting to the view and lists it, as for an agent
        #[cfg(not(target_family = "wasm"))]
        if self.store.read(cx).runs_in_core(&view.recording.path) {
            let given = match self.parameters_by_name(cx) {
                Ok(given) => given,
                Err(e) => return status(self, e, cx),
            };
            let (node, probe) = (view.id.clone(), request.probe);
            self.store.update(cx, |s, cx| {
                let body = serde_json::json!({
                    "sorter": sorter, "doc": s.session_id(), "view": node, "parameters": given, "probe": probe,
                    "start_sec": start, "duration_sec": duration, "again": true,
                });
                let method = dspk_electrophysiology::sorting::calls::START;
                let start = RunStart { method, body, doing: "Sorting".into(), made: "/sorting" };
                s.start_run_on([node], label, start, |_, _, _| {}, cx)
            });
            return;
        }
        // results/ is made the first time
        if let Some(dir) = request.output.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        let node = view.id.clone();
        self.store.update(cx, |s, cx| {
            s.start_job_on([node], label, move |send| crate::sort::sort(request, move |m| send(m)), done, cx)
        });
    }

    /// The parameters away from their defaults, by name.
    #[cfg(not(target_family = "wasm"))]
    fn parameters_by_name(&self, cx: &App) -> Result<std::collections::BTreeMap<String, String>, String> {
        let given = self.inputs.iter().map(|p| p.checked(cx).map(|v| Some((p.param.name.clone(), v?))));
        Ok(given.collect::<Result<Vec<_>, _>>()?.into_iter().flatten().collect())
    }

    /// What the controls ask for: `sorter` on `view`, as plain data, started at `started` (Unix
    /// seconds; in the output's name). `Err`: a value is refused, and why.
    fn request(
        &self,
        view: &ViewDoc,
        sorter: &str,
        raw_input: bool,
        started: u64,
        cx: &App,
    ) -> Result<SortRequest, String> {
        let (start_sec, duration_sec) = self.part(cx)?;
        let parameters = self
            .inputs
            .iter()
            .map(|p| p.checked(cx).map(|v| v.map(|v| Parameter::new(&p.param.flag, v))))
            .collect::<Result<Vec<_>, _>>()?;
        // A sorter that preprocesses itself reads the recording as stored, never the view's output
        // (filtering twice); the others read what the view's processing writes
        let processed = !raw_input && view.ops.iter().any(|o| o.enabled);
        let recording = &view.recording;
        let mut request = SortRequest {
            sorter: sorter.to_string(),
            recording: recording.path.clone(),
            source: recording.source.clone(),
            input: if processed {
                SortInput::Processed(processed_path(&recording.path, &view.id))
            } else {
                SortInput::Raw
            },
            start_sec,
            duration_sec,
            probe: PROBES[state(cx).map_or(0, |s| s.read(cx).probe)].0.map(str::to_string),
            parameters: parameters.into_iter().flatten().collect(),
            output: PathBuf::new(),
        };
        // Named after the part, on a server too, so runs of different parts do not collide
        let run = match remote::parse_uri(&recording.path) {
            Some((_, path)) => names::remote_run_path(Path::new(&path), sorter, start_sec, duration_sec),
            None => names::run_path(request.reads().0, sorter, start_sec, duration_sec),
        };
        request.output = names::stamped(&run, started);
        Ok(request)
    }

    /// Shows run `path` (links it to the view; Explore, Curation and this follow).
    pub(super) fn show_run(&mut self, path: PathBuf, cx: &mut Context<Self>) {
        crate::spikes::runs::show(&self.store, path, cx);
    }
}
