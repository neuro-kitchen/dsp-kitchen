use super::*;

impl Store {
    // ------------------------------------------------------------------------
    // Jobs (one at a time)
    // ------------------------------------------------------------------------

    /// Starts a job: `start` gets the sender of its messages and returns its cancel handle;
    /// `done` runs on the UI thread with the file it wrote.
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

    /// Writes the chain of graph node `id` (a write or view node) to the project's
    /// `results/<recording>.<id>.processed.zarr`, listed in `project.dspk.json`.
    pub fn write_node(&mut self, id: &str, cx: &mut Context<Self>) {
        let Some((recording, ops)) = self.doc.graph.chain(id, &self.doc.recipes) else {
            self.set_status(format!("{id} is not connected to a recording"), cx);
            return;
        };
        let v = ViewDoc {
            id: id.to_string(),
            drv_id: None,
            name: id.to_string(),
            recording,
            ops,
            display: Default::default(),
            plugins: Default::default(),
        };
        self.write_view(v, cx);
    }

    /// The write nodes fed by source node `id` (with their chains).
    pub fn writes_of(&self, id: &str) -> Vec<String> {
        let g = &self.doc.graph;
        g.descendants(id)
            .into_iter()
            .filter(|d| matches!(g.node(d).map(|n| &n.kind), Some(dspk_session::graph::NodeKind::Write {})))
            .collect()
    }

    /// Writes every output of source node `id` in one read of its recording.
    pub fn write_source(&mut self, id: &str, cx: &mut Context<Self>) {
        let writes = self.writes_of(id);
        if writes.len() < 2 {
            if let Some(w) = writes.first().cloned() {
                self.write_node(&w, cx);
            }
            return;
        }
        let mut chains = Vec::new();
        let mut outputs = Vec::new();
        // (recording, output): listed in project.dspk.json once written
        let mut listed = Vec::new();
        for w in &writes {
            let Some((recording, ops)) = self.doc.graph.chain(w, &self.doc.recipes) else { continue };
            let v = ViewDoc {
                id: w.clone(),
                drv_id: None,
                name: w.clone(),
                recording: recording.clone(),
                ops: ops.clone(),
                display: Default::default(),
                plugins: Default::default(),
            };
            if jobs::gives_events(&v) {
                // Events are found on their own (a branched run writes signals)
                self.set_status(format!("{w} gives events: run it on its own (double-click it)"), cx);
                continue;
            }
            outputs.push(jobs::processed_path(&recording.path, w));
            listed.push((recording.path.clone(), outputs[outputs.len() - 1].clone()));
            chains.push(ViewDoc {
                id: w.clone(),
                drv_id: None,
                name: w.clone(),
                recording,
                ops,
                display: Default::default(),
                plugins: Default::default(),
            });
        }
        let n = chains.len();
        let nodes: std::collections::BTreeSet<String> = writes.iter().flat_map(|w| self.chain_nodes(w)).collect();
        self.start_job_on(
            nodes,
            format!("Write {n} outputs"),
            move |send| jobs::write_branches(chains, outputs, move |m| send(m)),
            move |s, _, cx| {
                #[cfg(not(target_family = "wasm"))]
                for (recording, output) in &listed {
                    jobs::record_result(recording, output, "processed");
                }
                #[cfg(target_family = "wasm")]
                let _ = &listed;
                s.set_status(format!("Written: {n} outputs in one read"), cx)
            },
            cx,
        );
    }

    /// Shows view `id` in Explore, opening its recording when another one is open.
    pub fn show_view(&mut self, id: &str, cx: &mut Context<Self>) {
        let Some(v) = self.doc.view(id).cloned() else {
            self.set_status(format!("{id} is not connected to a recording yet"), cx);
            return;
        };
        let _ = self.execute(SessionCommand::SelectView { view: id.to_string() }, cx);
        let open = self.recording.as_ref().and_then(|r| r.path.clone());
        if open.as_deref() != Some(v.recording.path.as_path()) {
            self.open(v.recording.path.clone(), cx);
        }
        self.set_workspace(Workspace::Explore, cx);
        if v.display.layout == dspk_session::session::ViewLayout::Epochs {
            cx.emit(AppEvent::ShowEpochs(id.to_string()));
        }
    }

    /// The event set a Write of `view`'s chain saved (the same recording and ops), if any.
    pub fn saved_events_of(&self, view: &ViewDoc) -> Option<&dspk_session::epoch::EventSetDoc> {
        let g = &self.doc.graph;
        g.nodes.iter().filter(|n| matches!(n.kind, dspk_session::graph::NodeKind::Write {})).find_map(|w| {
            let (recording, ops) = g.chain(&w.id, &self.doc.recipes)?;
            if recording.path != view.recording.path || ops != view.ops {
                return None;
            }
            let table = crate::data::derived::events_group(&recording.path, &w.id);
            self.doc.event_sets.iter().find(|s| s.table == table)
        })
    }

    /// Writes the active view (its recording through its enabled ops) to the project's
    /// `results/<recording>.<view>.processed.zarr`, listed in `project.dspk.json`.
    pub fn write_active_view(&mut self, cx: &mut Context<Self>) {
        let Some(v) = self.doc.active().cloned() else { return };
        self.write_view(v, cx);
    }

    pub(super) fn write_view(&mut self, v: ViewDoc, cx: &mut Context<Self>) {
        if !v.ops.iter().any(|o| o.enabled) {
            self.set_status(format!("{}: no enabled ops to write", v.name), cx);
            return;
        }
        if jobs::gives_events(&v) {
            return self.write_events(v, cx);
        }
        let output = jobs::processed_path(&v.recording.path, &v.id);
        let recording = v.recording.path.clone();
        let nodes = self.chain_nodes(&v.id);
        self.start_job_on(
            nodes,
            format!("Write {}", v.name),
            move |send| jobs::write_view(&v, output, move |m| send(m)),
            move |s, path, cx| {
                #[cfg(not(target_family = "wasm"))]
                jobs::record_result(&recording, &path, "processed");
                s.set_status(format!("Written: {}", dspk_session::paths::short_path(&path)), cx)
            },
            cx,
        );
    }

    /// Finds the events of `v` (a chain ending with Crossings) into the recording's derived store,
    /// `events/<write id>`, and adds them to the session as an event set (ticks on its traces).
    pub(super) fn write_events(&mut self, v: ViewDoc, cx: &mut Context<Self>) {
        let recording = v.recording.path.clone();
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
            },
            cx,
        );
    }
}
