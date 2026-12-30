use super::*;

impl Store {
    // ------------------------------------------------------------------------
    // Views of the session document on the open recording
    // ------------------------------------------------------------------------

    /// The active view of the session document.
    pub fn active_view(&self) -> Option<&ViewDoc> {
        self.doc.active()
    }

    /// Whether `view` reads source `source` of the open recording.
    pub(super) fn on_open_recording(&self, view: &ViewDoc, source: &str) -> bool {
        let Some(rec) = &self.recording else { return false };
        let Some(path) = &rec.path else { return false };
        let default = rec.sources.default_entry().id.clone();
        view.recording.path == *path && view.recording.source.as_deref().unwrap_or(&default) == source
    }

    /// Source id (of the open recording) a view reads.
    pub fn view_source(&self, view: &ViewDoc) -> String {
        let default = self.sources().map(|s| s.default_entry().id.clone()).unwrap_or_default();
        view.recording.source.clone().unwrap_or(default)
    }

    /// What views of `source` draw: the active view's processed preview when it reads `source`,
    /// shows `processed` and has enabled ops; else `None` (the raw recording).
    pub fn signal_for(&self, source: &str) -> Option<Arc<dyn SignalBackend>> {
        let v = self.doc.active()?;
        if v.display.show != Show::Processed || !self.on_open_recording(v, source) {
            return None;
        }
        self.previews
            .get(&v.id)
            .map(|p| p.clone() as Arc<dyn SignalBackend>)
            .or_else(|| self.remote_previews.get(&v.id).cloned())
    }

    /// The session view showing `source` of the open recording with all its channels (made when
    /// none does; it becomes the active view then); `None` for a recording without a file.
    pub fn view_for_source(&mut self, source: &str, cx: &mut Context<Self>) -> Option<String> {
        let rec = self.recording.as_ref()?;
        let path = rec.path.clone()?;
        let default = rec.sources.default_entry().id.clone();
        let shows = |v: &ViewDoc| {
            v.recording.path == path
                && v.recording.source.as_deref().unwrap_or(&default) == source
                && v.recording.channels.is_none()
        };
        if let Some(v) = self.doc.views.iter().find(|v| shows(v)) {
            return Some(v.id.clone());
        }
        // Whoever asks does so again when the session is there (`Changed::Views`)
        #[cfg(not(target_family = "wasm"))]
        if self.projects.is_opening() {
            return None;
        }
        let recording = RecordingRef {
            path: path.clone(),
            source: Some(source.to_string()),
            channels: None,
            start_sec: None,
            end_sec: None,
        };
        self.execute(SessionCommand::OpenView { recording, name: None }, cx).ok()?;
        let id = self.doc.views.iter().find(|v| shows(v)).map(|v| v.id.clone());
        if let Some(id) = &id {
            self.rebuild_preview(id, cx);
        }
        id
    }

    /// Closes session view `id` when it holds no work: no ops (its source feeds it directly),
    /// all channels, its default name, no plugin data. Views with work stay (the Pipeline shows them).
    pub fn close_view_if_untouched(&mut self, id: &str, cx: &mut Context<Self>) {
        let Some(v) = self.doc.view(id) else { return };
        let direct = self
            .doc
            .graph
            .input(id)
            .and_then(|i| self.doc.graph.node(i))
            .is_some_and(|n| matches!(n.kind, dspk_session::graph::NodeKind::Source { .. }));
        let untouched = direct
            && v.ops.is_empty()
            && v.recording.channels.is_none()
            && v.name == dspk_session::session::view_name(&v.recording)
            && v.plugins.is_empty();
        if untouched {
            let _ = self.execute(SessionCommand::CloseView { view: id.to_string() }, cx);
        }
    }

    /// What session view `view` draws when it shows its processed preview (it has enabled ops and
    /// `Show::Processed`); `None`: the recording as stored.
    pub fn preview_of(&self, view: &str) -> Option<Arc<dyn SignalBackend>> {
        let v = self.doc.view(view)?;
        if v.display.show != Show::Processed {
            return None;
        }
        self.previews
            .get(view)
            .map(|p| p.clone() as Arc<dyn SignalBackend>)
            .or_else(|| self.remote_previews.get(view).cloned())
    }

    /// Whether the visible window of `samples` samples is previewed processed (else raw).
    pub fn preview_covers(&self, source: &str, samples: u64) -> Option<bool> {
        let v = self.doc.active()?;
        if v.display.show != Show::Processed || !self.on_open_recording(v, source) {
            return None;
        }
        if let Some(p) = self.previews.get(&v.id) {
            return Some(p.covers(samples));
        }
        // Processed elsewhere: by this page's engine (a browser's limit) or the server (a
        // computer's); past it the view is drawn raw, and the panel says so
        self.remote_previews.contains_key(&v.id).then(|| {
            let channels = v
                .recording
                .channels
                .as_ref()
                .map_or_else(|| self.sources().map_or(0, |s| s.entry(source).channels), Vec::len);
            use dspk_pipeline::view::{PREVIEW_MAX_TILES, PREVIEW_MAX_VALUES_BROWSER, PREVIEW_MAX_VALUES_DEVICE};
            let max = if crate::platform::remote::runs_alone() {
                PREVIEW_MAX_VALUES_BROWSER
            } else {
                PREVIEW_MAX_VALUES_DEVICE
            };
            channels as u64 * samples <= (max * PREVIEW_MAX_TILES) as u64
        })
    }

    /// `DSPK_VIEWS=core`: the preview of `v` is the core's own signal, made in the background (a
    /// whitening is fitted) while the view draws the recording as stored. False: not a file here.
    #[cfg(not(target_family = "wasm"))]
    fn preview_from_core(&mut self, v: &ViewDoc, source: &str, cx: &mut Context<Self>) -> bool {
        let Some(path) = self.recording.as_ref().and_then(|r| r.path.clone()).filter(|p| p.is_file() || p.is_dir())
        else {
            return false;
        };
        let nodes = |v: &ViewDoc| -> Vec<serde_json::Value> {
            v.ops.iter().filter(|o| o.enabled).filter_map(|o| serde_json::to_value(&o.node).ok()).collect()
        };
        let rows = |v: &ViewDoc| -> Vec<u32> { v.recording.channels.iter().flatten().map(|&c| c as u32).collect() };
        let steps = kitchen_client::Processing { rows: rows(v), nodes: nodes(v) };
        let (id, name, source) = (v.id.clone(), v.name.clone(), source.to_string());
        let task = cx.background_spawn({
            let (steps, source) = (steps.clone(), source.clone());
            async move {
                let core = crate::data::core::of(&crate::data::core::folder_of(&path))?;
                core.views().signal(&path, &source, Some(&steps))
            }
        });
        cx.spawn(async move |this, cx| {
            let made = task.await;
            let _ = this.update(cx, |s, cx| {
                // Another preview was asked for meanwhile
                let same = |v: &ViewDoc| rows(v) == steps.rows && nodes(v) == steps.nodes;
                if !s.doc.view(&id).is_some_and(|v| same(v) && s.on_open_recording(v, &source)) {
                    return;
                }
                match made {
                    Ok(signal) => {
                        let (tx, mut rx) = crate::data::channel::unbounded::<Progress>();
                        signal.watch(Arc::new(move |progress| {
                            let _ = tx.try_send(progress);
                        }));
                        s.remote_previews.insert(id, signal);
                        cx.spawn(async move |this, cx| {
                            while rx.recv().await.is_ok() {
                                // One redraw for what came meanwhile
                                while rx.try_recv().is_some() {}
                                let told = |_: &mut Self, cx: &mut Context<Self>| {
                                    cx.emit(AppEvent::PyramidProgress(source.clone()))
                                };
                                if this.update(cx, told).is_err() {
                                    break;
                                }
                            }
                        })
                        .detach();
                        cx.emit(AppEvent::WindowMoved);
                    }
                    Err(e) => s.set_status(format!("{name}: {e}"), cx),
                }
            });
        })
        .detach();
        true
    }

    /// Rebuilds the preview of view `id` from its enabled ops (none: no preview).
    pub(super) fn rebuild_preview(&mut self, id: &str, cx: &mut Context<Self>) {
        self.previews.remove(id);
        self.remote_previews.remove(id);
        let Some(v) = self.doc.view(id).cloned() else { return };
        let source = self.view_source(&v);
        if !self.on_open_recording(&v, &source) {
            return;
        }
        let Some(sources) = self.sources().cloned() else { return };
        let ds = sources.get(&source);
        let Some(raw) = ds.source.clone() else { return };
        let plan = match self.view_plan(&v, ds.total_channels) {
            Ok(p) => p,
            Err(e) => {
                self.set_status(format!("{}: {e}", v.name), cx);
                return;
            }
        };
        if plan.steps.is_empty() {
            return;
        }
        // No compute here (a page without WebGPU): the server runs the steps of a recording it
        // holds (the ops go with each view). Any other recording is drawn as stored, and the
        // status says so (an empty plot would not)
        if let Err(e) = dspk_ops::base::ComputeTarget::from_env() {
            let ops: Vec<String> =
                v.ops.iter().filter(|o| o.enabled).filter_map(|o| serde_json::to_string(&o.node).ok()).collect();
            match crate::data::remote::processed(ds.signal(), v.recording.channels.clone().unwrap_or_default(), ops) {
                Some(p) => {
                    self.remote_previews.insert(id.to_string(), p);
                }
                None => self.set_status(
                    format!("{}: shown as stored; its processing is not applied in this page ({e})", v.name),
                    cx,
                ),
            }
            return;
        }
        #[cfg(not(target_family = "wasm"))]
        if dspk_stream::ViewsBy::from_env() == dspk_stream::ViewsBy::Core && self.preview_from_core(&v, &source, cx) {
            return;
        }
        // Flat single-workspace derived signal backed by `.dspk/cache/<rec>/drv/<drv_id>_drv_<source>.minmax`
        let drv_id = v.drv_id.as_deref().unwrap_or(&v.id);
        let rec_path = self.recording.as_ref().and_then(|r| r.path.as_deref());
        match self.chains.signal_for_drv(drv_id, rec_path, ds.signal().clone(), raw, &source, &plan) {
            Ok(Made::Ready(p)) => {
                // Forward processed pyramid progress through the same `PyramidProgress` event so
                // views repaint progressively as zoomed-out pages complete (zero ops in UI)
                let (tx, mut rx) = crate::data::channel::unbounded::<Progress>();
                let src = source.clone();
                cx.spawn(async move |this, cx| {
                    while rx.recv().await.is_ok() {
                        // One redraw for what came meanwhile
                        while rx.try_recv().is_some() {}
                        if this.update(cx, |_, cx| cx.emit(AppEvent::PyramidProgress(src.clone()))).is_err() {
                            break;
                        }
                    }
                })
                .detach();
                p.watch(Arc::new(move |prog| {
                    let _ = tx.try_send(prog);
                }));
                self.previews.insert(id.to_string(), p);
            }
            // A whitening fit reads the recording: it runs in the background (the view draws the
            // raw signal meanwhile) and the preview is built again when it is done
            Ok(Made::NeedsFit(job)) => {
                // Views waiting for the same fit are built again together
                if let Some(waiting) = self.whiten_fitting.get_mut(&job.key) {
                    if !waiting.iter().any(|w| w == id) {
                        waiting.push(id.to_string());
                    }
                    return;
                }
                self.whiten_fitting.insert(job.key.clone(), vec![id.to_string()]);
                self.set_status(format!("{}: fitting the whitening…", v.name), cx);
                let (name, chains, key) = (v.name.clone(), self.chains.clone(), job.key.clone());
                let task = cx.background_spawn(async move { job.run() });
                cx.spawn(async move |this, cx| {
                    let result = task.await;
                    let _ = this.update(cx, |s, cx| {
                        let waiting = s.whiten_fitting.remove(&key).unwrap_or_default();
                        match result {
                            Ok(w) => {
                                chains.put_fit(key, w);
                                s.set_status(format!("{name}: whitening fitted"), cx);
                                for view in &waiting {
                                    s.rebuild_preview(view, cx);
                                }
                                cx.emit(AppEvent::WindowMoved);
                            }
                            Err(e) => s.set_status(format!("{name}: whiten: {e}"), cx),
                        }
                    });
                })
                .detach();
            }
            Err(e) => self.set_status(format!("{}: {e}", v.name), cx),
        }
    }

    /// How view `v` is previewed, as the pipeline runs it: `group`, the channels it reads (its
    /// subset, or all `total`, through the remaps that open its chain: they fold into the read
    /// and may drop); `steps`, its processing on the device with each step's key (a remap between
    /// processing steps reorders there and keeps every channel); `shown`, the channels it ends
    /// with (through the remaps after the last processing step: they may drop). Resampling is not
    /// previewed.
    pub fn view_plan(&self, v: &ViewDoc, total: usize) -> Result<ViewPlan, String> {
        let group: Vec<usize> = v.recording.channels.clone().unwrap_or_else(|| (0..total).collect());
        let base_dir = self.doc_path.as_ref().and_then(|p| p.parent().map(Path::to_path_buf)).unwrap_or_default();
        let ops: Vec<&dspk_pipeline::Node> = v.ops.iter().filter(|o| o.enabled).map(|o| &o.node).collect();
        dspk_pipeline::view::view_plan(&ops, group, &base_dir)
    }

    /// The channels view `v` shows, in order (see [`Self::view_plan`]).
    pub fn view_channels(&self, v: &ViewDoc, total: usize) -> Result<Vec<usize>, String> {
        self.view_plan(v, total).map(|p| p.shown)
    }

    /// The active view's channels (its subset, through its remaps) become the shown
    /// selection of its source (once per change of them, so the user's own selection is kept
    /// otherwise).
    pub(super) fn apply_active_view(&mut self, cx: &mut Context<Self>) {
        let Some(v) = self.doc.active().cloned() else { return };
        let source = self.view_source(&v);
        if !self.on_open_recording(&v, &source) {
            return;
        }
        let total = self.sources().map_or(0, |ss| ss.entry(&source).channels);
        let channels = match self.view_channels(&v, total) {
            Ok(c) => c,
            Err(e) => {
                self.set_status(format!("{}: {e}", v.name), cx);
                v.recording.channels.clone().unwrap_or_else(|| (0..total).collect())
            }
        };
        let subset = (channels.len() != total || channels.iter().enumerate().any(|(i, &c)| i != c)).then_some(channels);
        let key = (v.id.clone(), subset.clone());
        if self.applied_view.as_ref() == Some(&key) {
            return;
        }
        self.applied_view = Some(key);
        match subset {
            Some(ch) => self.set_selection(&source, ch, cx),
            None => self.select_all(&source, cx),
        }
    }

    /// What follows a change of the document: previews, the selection, redraws.
    pub(super) fn changed(&mut self, change: &Changed, cx: &mut Context<Self>) {
        match change {
            Changed::Views => {
                let ids: Vec<String> = self.doc.views.iter().map(|v| v.id.clone()).collect();
                self.previews.retain(|id, _| ids.contains(id));
                self.remote_previews.retain(|id, _| ids.contains(id));
                if let Some(id) = self.doc.active_view.clone() {
                    if !self.previews.contains_key(&id) && !self.remote_previews.contains_key(&id) {
                        self.rebuild_preview(&id, cx);
                    }
                }
                self.picked_op = None;
                self.apply_active_view(cx);
                cx.emit(AppEvent::WindowMoved);
            }
            Changed::Ops(id) => {
                self.rebuild_preview(id, cx);
                // A remap at the head of the chain changes the channels shown
                if self.doc.active_view.as_deref() == Some(id.as_str()) {
                    self.apply_active_view(cx);
                }
                if self.picked_op.as_ref().is_some_and(|op| self.doc.view(id).is_some_and(|v| v.op(op).is_none())) {
                    self.picked_op = None;
                }
                cx.emit(AppEvent::WindowMoved);
            }
            Changed::Display(_) | Changed::Plugin(..) => cx.emit(AppEvent::WindowMoved),
            Changed::Graph | Changed::Timeline | Changed::Files => {}
        }
    }

    /// Views redraw (a plugin's overlay changed).
    pub fn redraw(&mut self, cx: &mut Context<Self>) {
        cx.emit(AppEvent::WindowMoved);
        cx.notify();
    }

    /// The channel the Processing panel is about (`None`: none).
    pub fn pick_channel(&mut self, channel: Option<usize>, cx: &mut Context<Self>) {
        self.picked_channel = channel;
        cx.emit(AppEvent::Picked);
        cx.notify();
    }

    /// The op of the active view selected in the Processing panel.
    pub fn pick_op(&mut self, op: Option<String>, cx: &mut Context<Self>) {
        self.picked_op = op;
        cx.emit(AppEvent::Picked);
        cx.notify();
    }
}
