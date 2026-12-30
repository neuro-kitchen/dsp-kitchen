use super::*;

/// Outputs to write, one job after the other; those of a batch in one read of their recording.
type WriteBatches = std::collections::VecDeque<Vec<ViewDoc>>;

impl Store {
    // ------------------------------------------------------------------------
    // Jobs (one at a time)
    // ------------------------------------------------------------------------

    /// Starts a job ([`Self::start_job`]) that works on graph nodes `nodes`: they show running on
    /// the Pipeline canvas until it ends, then done or failed. `false` (nothing marked) when
    /// another job is running.
    pub fn start_job_on(
        &mut self,
        nodes: impl IntoIterator<Item = String>,
        label: impl Into<String>,
        start: impl FnOnce(Box<dyn Fn(JobMessage) + Send + Sync>) -> Cancel,
        done: impl FnOnce(&mut Self, PathBuf, &mut Context<Self>) + 'static,
        cx: &mut Context<Self>,
    ) -> bool {
        if !self.start_job(label, start, done, cx) {
            return false;
        }
        self.mark_job_nodes(nodes, cx);
        true
    }

    /// The running job's graph nodes (only from [`Self::start_job_on`], right after it starts).
    pub(super) fn mark_job_nodes(&mut self, ids: impl IntoIterator<Item = String>, cx: &mut Context<Self>) {
        let since = Instant::now();
        self.job_nodes = ids.into_iter().collect();
        for id in &self.job_nodes {
            self.node_status.insert(id.clone(), NodeRun::Running { line: String::new(), fraction: None, since });
        }
        cx.emit(AppEvent::JobChanged);
    }

    /// The job's nodes: done (with how long it took) or failed.
    pub(super) fn finish_job_nodes(&mut self, failed: Option<String>) {
        for id in std::mem::take(&mut self.job_nodes) {
            let status = match (&failed, self.node_status.get(&id)) {
                (Some(e), _) => NodeRun::Failed(e.clone()),
                (None, Some(NodeRun::Running { since, .. })) => NodeRun::Done { took: since.elapsed() },
                (None, _) => NodeRun::Done { took: Duration::ZERO },
            };
            self.node_status.insert(id, status);
        }
    }

    /// The nodes a write of `id` runs: `id` and everything upstream of it.
    pub(super) fn chain_nodes(&self, id: &str) -> Vec<String> {
        let mut ids: Vec<String> = self.doc.graph.ancestors(id).into_iter().collect();
        ids.push(id.to_string());
        ids
    }

    /// Starts a job: `start` gets the sender of its messages and returns its cancel handle;
    /// `done` runs on the UI thread with the file it wrote. `false` when another job is running.
    pub fn start_job(
        &mut self,
        label: impl Into<String>,
        start: impl FnOnce(Box<dyn Fn(JobMessage) + Send + Sync>) -> Cancel,
        done: impl FnOnce(&mut Self, PathBuf, &mut Context<Self>) + 'static,
        cx: &mut Context<Self>,
    ) -> bool {
        if self.job.is_some() {
            self.set_status("Another job is running: wait for it or cancel it", cx);
            return false;
        }
        let label = label.into();
        self.last_failed = None;
        let (tx, mut rx) = crate::data::channel::unbounded::<JobMessage>();
        let cancel = start(Box::new(move |m| {
            let _ = tx.try_send(m);
        }));
        let shell_job = kitchen_shell::jobs::start("job", &label, false).ok();
        self.job = Some(RunningJob::new(label.clone(), cancel, shell_job));
        self.set_status(format!("{label}…"), cx);
        cx.emit(AppEvent::JobChanged);
        // The frame's cancel button cancels the job (checked every 250 ms while it runs)
        cx.spawn(async move |this, cx| {
            loop {
                cx.background_executor().timer(std::time::Duration::from_millis(250)).await;
                let running = this.update(cx, |s, cx| {
                    let Some(j) = &s.job else { return false };
                    if j.shell_job.as_ref().is_some_and(|h| h.cancelled()) && !j.cancel.cancelled() {
                        s.cancel_job(cx);
                    }
                    true
                });
                if !matches!(running, Ok(true)) {
                    break;
                }
            }
        })
        .detach();
        let mut done = Some(done);
        cx.spawn(async move |this, cx| {
            while let Ok(m) = rx.recv().await {
                let finished = matches!(m, JobMessage::Done(_) | JobMessage::Failed(_));
                let alive = this.update(cx, |s, cx| {
                    match m {
                        JobMessage::Stage { .. } | JobMessage::Log(_) => {
                            if let Some(j) = &mut s.job {
                                j.take(&m);
                            }
                        }
                        JobMessage::Progress(line, fraction) => {
                            if let Some(j) = &mut s.job {
                                j.line = line.clone();
                                j.fraction = fraction.or(j.fraction);
                                if let Some(h) = &j.shell_job {
                                    h.set(&format!("{label}: {line}"), j.fraction);
                                }
                            }
                            for id in s.job_nodes.clone() {
                                if let Some(NodeRun::Running { line: l, fraction: f, .. }) = s.node_status.get_mut(&id)
                                {
                                    *l = line.clone();
                                    *f = fraction.or(*f);
                                }
                            }
                            s.status = format!("{label}: {line}");
                            cx.emit(AppEvent::Status);
                        }
                        JobMessage::Done(path) => {
                            s.job = None;
                            s.finish_job_nodes(None);
                            s.set_status(format!("{label}: done ({})", file_label(&path)), cx);
                            // What the session made (Analysis ▸ This session)
                            kitchen_shell::activity::produced(&label, vec![path.display().to_string()]);
                            if let Some(done) = done.take() {
                                done(s, path, cx);
                            }
                        }
                        JobMessage::Failed(e) => {
                            s.job = None;
                            s.last_failed = Some((label.clone(), e.clone()));
                            s.finish_job_nodes(Some(e.clone()));
                            s.set_status(format!("{label}: {e}"), cx);
                        }
                    }
                    cx.emit(AppEvent::JobChanged);
                });
                if alive.is_err() || finished {
                    // A run somebody else started meanwhile is shown next
                    #[cfg(not(target_family = "wasm"))]
                    let _ = this.update(cx, |s, cx| s.show_next_run(cx));
                    break;
                }
            }
        })
        .detach();
        true
    }

    pub fn cancel_job(&mut self, cx: &mut Context<Self>) {
        if let Some(j) = &self.job {
            j.cancel.cancel();
            self.set_status(format!("Cancelling {}…", j.label), cx);
        }
    }

    /// The chain of graph node `id` (a write node) as a view; `None`: not joined to a recording.
    fn written_view(&self, id: &str) -> Option<ViewDoc> {
        let (recording, ops) = self.doc.graph.chain(id, &self.doc.recipes)?;
        Some(ViewDoc {
            id: id.to_string(),
            drv_id: None,
            name: id.to_string(),
            recording,
            ops,
            display: Default::default(),
            plugins: Default::default(),
        })
    }

    /// Writes the outputs `ids` (write nodes) to the project's
    /// `results/<recording>.<id>.processed.zarr`, listed in `project.dspk.json`. Outputs of one
    /// recording go in one read of it when they can; the others follow, one job after the other
    /// (a job that fails stops them). Returns the outputs being written; the status says why the
    /// others are not.
    pub fn write_outputs(&mut self, ids: &[String], cx: &mut Context<Self>) -> Vec<String> {
        if self.job.is_some() {
            self.set_status("Another job is running: wait for it or cancel it", cx);
            return Vec::new();
        }
        let (mut batches, mut writing, mut left_out) = (WriteBatches::new(), Vec::new(), Vec::new());
        for id in ids {
            let Some(v) = self.written_view(id) else {
                left_out.push(format!("{id} is not connected to a recording"));
                continue;
            };
            if !v.ops.iter().any(|o| o.enabled) {
                left_out.push(format!("{id}: no enabled ops to write"));
                continue;
            }
            writing.push(id.clone());
            match batches.iter_mut().find(|b| jobs::branches_together(&b[0], &v)) {
                Some(batch) => batch.push(v),
                None => batches.push_back(vec![v]),
            }
        }
        if !left_out.is_empty() {
            self.set_status(left_out.join("; "), cx);
        }
        self.write_batches(batches, cx);
        writing
    }

    /// How the core writes `outputs` of `recording`; `None`: it cannot, and the app does.
    #[cfg(not(target_family = "wasm"))]
    fn write_start(&self, recording: &Path, outputs: &[&str], doing: String) -> Option<super::RunStart> {
        let doc = self.session_id().filter(|_| self.runs_in_core(recording))?;
        let body = serde_json::json!({ "doc": doc, "outputs": outputs, "replace": true });
        Some(super::RunStart { method: super::runs::WRITE, body, doing, made: "/written/0/path" })
    }

    /// Writes the first of `batches`, then the rest.
    fn write_batches(&mut self, mut batches: WriteBatches, cx: &mut Context<Self>) {
        let Some(mut batch) = batches.pop_front() else { return };
        if batch.len() == 1 {
            return self.write_view(batch.remove(0), batches, cx);
        }
        let names = batch.iter().map(|v| v.id.as_str()).collect::<Vec<_>>().join(", ");
        // (recording, output): listed in project.dspk.json once written
        let listed: Vec<(PathBuf, PathBuf)> =
            batch.iter().map(|v| (v.recording.path.clone(), jobs::processed_path(&v.recording.path, &v.id))).collect();
        let outputs = listed.iter().map(|(_, output)| output.clone()).collect();
        let nodes: std::collections::BTreeSet<String> = batch.iter().flat_map(|v| self.chain_nodes(&v.id)).collect();
        #[cfg(not(target_family = "wasm"))]
        {
            let ids: Vec<&str> = batch.iter().map(|v| v.id.as_str()).collect();
            let doing = format!("Writing {} outputs in one read", ids.len());
            if let Some(start) = self.write_start(&batch[0].recording.path, &ids, doing) {
                let done = {
                    let names = names.clone();
                    move |s: &mut Self, _: PathBuf, cx: &mut Context<Self>| {
                        s.set_status(format!("Written: {names} (one read)"), cx);
                        s.write_batches(batches, cx);
                    }
                };
                self.start_run_on(nodes, format!("Write {names}"), start, done, cx);
                return;
            }
        }
        self.start_job_on(
            nodes,
            format!("Write {names}"),
            move |send| jobs::write_branches(batch, outputs, send),
            move |s, _, cx| {
                #[cfg(not(target_family = "wasm"))]
                for (recording, output) in &listed {
                    jobs::record_result(recording, output, "processed");
                }
                #[cfg(target_family = "wasm")]
                let _ = listed;
                s.set_status(format!("Written: {names} (one read)"), cx);
                s.write_batches(batches, cx);
            },
            cx,
        );
    }

    /// Writes the active view (its recording through its enabled ops) to the project's
    /// `results/<recording>.<view>.processed.zarr`, listed in `project.dspk.json`.
    pub fn write_active_view(&mut self, cx: &mut Context<Self>) {
        let Some(v) = self.doc.active().cloned() else { return };
        self.write_view(v, WriteBatches::new(), cx);
    }

    /// Writes `v`, then the batches of `rest`.
    fn write_view(&mut self, v: ViewDoc, rest: WriteBatches, cx: &mut Context<Self>) {
        if !v.ops.iter().any(|o| o.enabled) {
            self.set_status(format!("{}: no enabled ops to write", v.name), cx);
            return;
        }
        if jobs::gives_events(&v) {
            return self.write_events(v, rest, cx);
        }
        let output = jobs::processed_path(&v.recording.path, &v.id);
        let recording = v.recording.path.clone();
        let nodes = self.chain_nodes(&v.id);
        #[cfg(not(target_family = "wasm"))]
        if let Some(start) = self.write_start(&recording, &[&v.id], format!("Writing {}", jobs::file_name(&output))) {
            let done = move |s: &mut Self, _: PathBuf, cx: &mut Context<Self>| {
                s.set_status(format!("Written: {}", dspk_session::paths::short_path(&output)), cx);
                s.write_batches(rest, cx);
            };
            self.start_run_on(nodes, format!("Write {}", v.name), start, done, cx);
            return;
        }
        self.start_job_on(
            nodes,
            format!("Write {}", v.name),
            move |send| jobs::write_view(&v, output, move |m| send(m)),
            move |s, path, cx| {
                #[cfg(not(target_family = "wasm"))]
                jobs::record_result(&recording, &path, "processed");
                s.set_status(format!("Written: {}", dspk_session::paths::short_path(&path)), cx);
                s.write_batches(rest, cx);
            },
            cx,
        );
    }

    /// Finds the events of `v` (a chain ending with Crossings) into the recording's derived store,
    /// `events/<write id>`, and adds them to the session as an event set (ticks on its traces); then
    /// writes the batches of `rest`.
    fn write_events(&mut self, v: ViewDoc, rest: WriteBatches, cx: &mut Context<Self>) {
        let recording = v.recording.path.clone();
        #[cfg(not(target_family = "wasm"))]
        if let Some(start) = self.write_start(&recording, &[&v.id], "Finding events".into()) {
            // The core adds the set to the session; its table is read again for the traces
            let table = crate::data::derived::events_group(&recording, &v.id);
            let done = move |s: &mut Self, _: PathBuf, cx: &mut Context<Self>| {
                let read = table.clone();
                let said = move |s: &mut Self, cx: &mut Context<Self>| {
                    let n = s.event_tables.get(&table).map_or(0, |t| t.events.len());
                    s.set_status(format!("{n} events: {}", dspk_session::paths::short_path(&table)), cx);
                };
                s.read_tables(vec![read], said, cx);
                s.write_batches(rest, cx);
            };
            self.start_run_on(self.chain_nodes(&v.id), format!("Events {}", v.name), start, done, cx);
            return;
        }
        if let Err(e) = crate::data::derived::ensure(&recording, &["/events"]) {
            self.set_status(format!("Events of {}: {e}", dspk_session::paths::short_path(&recording)), cx);
            return;
        }
        let output = crate::data::derived::events_group(&recording, &v.id);
        let nodes = self.chain_nodes(&v.id);
        let name = v.name.clone();
        self.start_job_on(
            nodes,
            format!("Events {}", v.name),
            move |send| jobs::write_events(&v, output, move |m| send(m)),
            move |s, path, cx| {
                // The set keeps its look when it is found again
                let set = match s.doc.event_sets.iter().find(|e| e.table == path) {
                    Some(e) => e.clone(),
                    None => dspk_session::epoch::EventSetDoc::new(recording.clone(), name.clone(), path.clone()),
                };
                s.add_event_set(set, cx);
                let n = s
                    .doc
                    .event_sets
                    .iter()
                    .find(|e| e.table == path)
                    .and_then(|e| s.events_of(e))
                    .map_or(0, |e| e.len());
                s.set_status(format!("{n} events: {}", dspk_session::paths::short_path(&path)), cx);
                s.write_batches(rest, cx);
            },
            cx,
        );
    }
}
