use super::*;

impl Store {
    // ------------------------------------------------------------------------
    // Recording
    // ------------------------------------------------------------------------

    /// Lists and opens `path`'s sources on a background thread.
    pub fn open(&mut self, path: PathBuf, cx: &mut Context<Self>) {
        // A project file (`project.dspk.json`): its recording (a converted one first), whose
        // results the project lists
        #[cfg(not(target_family = "wasm"))]
        let path = match project_recording(&path) {
            Some(recording) => recording,
            None => path,
        };
        // Its whole path, as the session keeps it: a core reads relative ones from its own folder
        #[cfg(not(target_family = "wasm"))]
        let path = if path.exists() { std::path::absolute(&path).unwrap_or(path) } else { path };
        if self.recording.as_ref().is_some_and(|r| r.path.as_ref() == Some(&path)) {
            return;
        }
        if let Some(at) = self.loaded.iter().position(|r| r.path.as_ref() == Some(&path)) {
            let recording = self.loaded.remove(at);
            self.install(recording, cx);
            return;
        }
        let name = path.file_name().map_or_else(|| path.display().to_string(), |n| n.to_string_lossy().into_owned());
        self.opening = Some(name.clone());
        self.set_status(format!("Opening {name}…"), cx);
        let task = cx.background_spawn({
            let path = path.clone();
            async move { SourceSet::open(&path) }
        });
        cx.spawn(async move |this, cx| {
            let result = task.await;
            let _ = this.update(cx, |store, cx| {
                store.opening = None;
                match result {
                    Ok(sources) => {
                        store.session.push_recent(&path);
                        let source = sources.default_entry().id.clone();
                        store.install(Recording::new(sources, Some(path.clone())), cx);
                        // The session of the recording's folder (`.dspk/session.json`): opening a
                        // recording opens its project, so another folder's views and pipelines stay
                        // in their own file; its view once the file is read
                        let follow: super::document::Loaded = {
                            let (path, source) = (path.clone(), source.clone());
                            Box::new(move |s: &mut Store, cx: &mut Context<Store>| {
                                s.ensure_view(&path, &source, cx);
                                s.load_extras(&path, cx);
                                // After the session is read: it says which recordings stay as they are
                                s.offer_convert(&path, cx);
                            })
                        };
                        #[cfg(not(target_family = "wasm"))]
                        let session = path.exists().then(|| Store::session_file_of(&path)).flatten();
                        #[cfg(target_family = "wasm")]
                        let session: Option<PathBuf> = None;
                        match session {
                            #[cfg(not(target_family = "wasm"))]
                            Some(file) => store.open_session(&path, file, follow, cx),
                            _ => follow(store, cx),
                        }
                    }
                    Err(e) => store.set_status(format!("Could not open {name}: {e:#}"), cx),
                }
            });
        })
        .detach();
    }

    /// Loads the recording at `path` beside the open one (it stays the active one), for views of
    /// both; [`AppEvent::RecordingLoaded`] when it is ready (at once when already loaded).
    pub fn load_beside(&mut self, path: PathBuf, cx: &mut Context<Self>) {
        if self.recordings().any(|r| r.path.as_ref() == Some(&path)) {
            cx.emit(AppEvent::RecordingLoaded(path));
            return;
        }
        let name = path.file_name().map_or_else(|| path.display().to_string(), |n| n.to_string_lossy().into_owned());
        self.set_status(format!("Loading {name}…"), cx);
        let task = cx.background_spawn({
            let path = path.clone();
            async move { SourceSet::open(&path) }
        });
        cx.spawn(async move |this, cx| {
            let result = task.await;
            let _ = this.update(cx, |store, cx| match result {
                Ok(sources) => {
                    store.loaded.retain(|r| r.path.as_ref() != Some(&path));
                    store.loaded.push(Recording::new(sources, Some(path.clone())));
                    store.set_status(format!("Loaded {name} beside the open recording"), cx);
                    cx.emit(AppEvent::RecordingLoaded(path));
                }
                Err(e) => store.set_status(format!("Could not load {name}: {e:#}"), cx),
            });
        })
        .detach();
    }

    /// The sources of the loaded recording at `path` (the open one, or one loaded beside it).
    pub fn sources_of(&self, path: &Path) -> Option<&Arc<SourceSet>> {
        self.recordings().find(|r| r.path.as_deref() == Some(path)).map(|r| &r.sources)
    }

    /// Seconds to add to the open recording's time to get `path`'s: the difference of their
    /// placements on the session's time (0 when either is not placed).
    pub fn time_offset_of(&self, path: &Path) -> f64 {
        let open = self.recording.as_ref().and_then(|r| r.path.clone());
        let at = |p: &Path| self.doc.placements.iter().find(|pl| pl.path == p).map(|pl| pl.start_sec);
        match (open.as_deref().and_then(at), at(path)) {
            (Some(a), Some(b)) => a - b,
            _ => 0.0,
        }
    }

    /// Asks "Which recording?" among `recordings` (a folder picked in a page: several, no
    /// project file); an empty list puts the question away.
    pub fn ask_which_recording(&mut self, recordings: Vec<String>, cx: &mut Context<Self>) {
        self.open_choice = recordings;
        cx.emit(AppEvent::OpenChoice);
        cx.notify();
    }

    /// Opens the recording at `path` on a server (a `dspk://` path: drawn from the server's
    /// pyramid, read there, nothing copied whole), like any recording: a view, recent files.
    pub fn open_remote(&mut self, profile: crate::data::remote::ServerProfile, path: String, cx: &mut Context<Self>) {
        crate::data::remote::set_profiles(&self.session.servers);
        self.open(crate::data::remote::uri(&profile.name, &path), cx);
    }

    /// Opens a procedural recording (noise, hum, drifting units) computed on demand.
    pub fn open_synthetic(&mut self, channels: usize, sample_rate: f64, duration_sec: f64, cx: &mut Context<Self>) {
        match Dataset::procedural(channels, sample_rate, duration_sec) {
            Ok(ds) => self.install(Recording::new(SourceSet::single(ds), None), cx),
            Err(e) => self.set_status(format!("Could not make a synthetic recording: {e:#}"), cx),
        }
    }

    /// Opens a device's run in progress (`first`: what it holds now) and keeps it growing with
    /// `grow` (a longer snapshot as the run goes on); the view follows the head until the user
    /// scrolls away ([`Self::follow_live`] returns to it).
    pub fn open_live(
        &mut self,
        label: String,
        first: Dataset,
        grow: LiveGrow,
        send: Option<LiveSend>,
        control: Option<LiveControl>,
        cx: &mut Context<Self>,
    ) {
        let mut recording = Recording::new(SourceSet::single(first), None);
        recording.name = label.clone();
        self.install(recording, cx);
        let end = self.timeline.total_duration_sec;
        self.timeline.set_window_range((end - LIVE_WINDOW_SEC).max(0.0), end);
        self.live = Some(LiveFollow {
            follow: true,
            last_end: self.timeline.window_start_sec + self.timeline.visible_window_sec,
            label,
            send,
            last_state: control.as_ref().map(|c| (c.state)()).unwrap_or_default(),
            control,
        });
        self.live_task = Some(cx.spawn(async move |this, cx| {
            loop {
                cx.background_executor().timer(LIVE_POLL).await;
                let g = grow.clone();
                let grown = cx.background_spawn(async move { g() }).await;
                let alive = this.update(cx, |s, cx| {
                    if s.live.is_none() {
                        return false;
                    }
                    if let Some(ds) = grown {
                        s.grow_live(ds, cx);
                    }
                    // The source stopped or started: its bar shows it, data or not
                    if let Some(live) = s.live.as_mut()
                        && let Some(state) = live.control.as_ref().map(|c| (c.state)())
                        && state != live.last_state
                    {
                        live.last_state = state;
                        cx.notify();
                    }
                    true
                });
                if !matches!(alive, Ok(true)) {
                    break;
                }
            }
        }));
        self.set_status("Live: the view follows the newest data; scroll back any time, ● Live returns to it", cx);
    }

    /// The run grew: its longer snapshot replaces the source; the window follows the head unless
    /// the user moved it.
    pub(super) fn grow_live(&mut self, dataset: Dataset, cx: &mut Context<Self>) {
        let (Some(rec), Some(live)) = (self.recording.as_mut(), self.live.as_mut()) else { return };
        let secs = if dataset.sample_rate > 0.0 { dataset.total_samples as f64 / dataset.sample_rate } else { 0.0 };
        rec.sources = Arc::new(SourceSet::single(dataset));
        let t = &mut self.timeline;
        if (t.window_start_sec + t.visible_window_sec - live.last_end).abs() > 1e-6 {
            live.follow = false;
        }
        t.total_duration_sec = secs.max(0.001);
        if live.follow {
            let w = t.visible_window_sec.min(secs.max(0.001));
            t.set_window_range((secs - w).max(0.0), secs);
            t.current_time_sec = secs;
        }
        live.last_end = t.window_start_sec + t.visible_window_sec;
        cx.emit(AppEvent::WindowMoved);
        cx.notify();
    }

    /// What the user asked of the live source's bar: follow it, or an action run on the source
    /// (off the UI thread; what it said goes to the status bar).
    pub fn live_action(&mut self, action: kitchen_ui::widgets::LiveAction, cx: &mut Context<Self>) {
        if action == kitchen_ui::widgets::LiveAction::Follow {
            return self.follow_live(cx);
        }
        let Some(control) = self.live.as_ref().and_then(|l| l.control.clone()) else { return };
        cx.spawn(async move |this, cx| {
            let said = cx.background_spawn(async move { (control.act)(action) }).await;
            let _ = this.update(cx, |s, cx| {
                s.set_status(said.unwrap_or_else(|e| format!("The device refused: {e}")), cx);
                cx.notify();
            });
        })
        .detach();
    }

    /// Back to the head of the run in progress, following it.
    pub fn follow_live(&mut self, cx: &mut Context<Self>) {
        let Some(live) = self.live.as_mut() else { return };
        live.follow = true;
        let t = &mut self.timeline;
        let end = t.total_duration_sec;
        let w = t.visible_window_sec;
        t.set_window_range((end - w).max(0.0), end);
        live.last_end = t.window_start_sec + t.visible_window_sec;
        cx.emit(AppEvent::WindowMoved);
        cx.notify();
    }

    /// Installs a recording directly (tests, command line).
    pub fn install(&mut self, recording: Recording, cx: &mut Context<Self>) {
        // Another recording: a run in progress shown before stops being followed
        self.live = None;
        self.live_task = None;
        self.reset_recording_state(recording.sources.extent_sec());
        self.selection =
            recording.sources.entries().iter().map(|e| (e.id.clone(), (0..e.channels).collect())).collect();
        // The offer is the open recording's (asked again once its session is read)
        if self.convert_offer.take().is_some() {
            self.convert_asking = false;
            cx.emit(AppEvent::ConvertOffer);
        }
        self.status = format!("Opened {} ({})", recording.name, recording.summary());
        // The one it replaces stays loaded (files only: a synthetic one is gone once replaced)
        if let Some(old) = self.recording.take().filter(|r| r.path.is_some() && r.path != recording.path) {
            self.loaded.retain(|r| r.path != old.path);
            self.loaded.push(old);
        }
        self.loaded.retain(|r| r.path.is_none() || r.path != recording.path);
        let videos_of = recording.path.clone();
        self.recording = Some(recording);
        self.save_session();
        // Its videos (the project's): known a moment later
        if !self.videos.is_empty() {
            self.videos.clear();
            cx.emit(AppEvent::VideosChanged);
        }
        if let Some(path) = videos_of {
            self.load_videos(&path, cx);
        }
        cx.emit(AppEvent::RecordingChanged);
        cx.emit(AppEvent::Status);
    }

    /// Drops what belongs to the recording shown so far (its overviews, previews, chains,
    /// selection and picks); the timeline starts over at `extent_sec` seconds.
    fn reset_recording_state(&mut self, extent_sec: f64) {
        self.stop_clock();
        self.timeline = TimelineState::new(extent_sec);
        self.selection.clear();
        self.pyramids.clear();
        self.pyramid_clock.clear();
        self.pyramid_ready = None;
        self.previews.clear();
        self.remote_previews.clear();
        self.chains = Arc::new(ProcessedChains::new(""));
        self.applied_view = None;
        self.picked_channel = None;
        self.picked_op = None;
    }

    /// Shows `source` of the recording at `path` in the Inspector (`None`: back to the view).
    pub fn inspect(&mut self, what: Option<(PathBuf, String)>, cx: &mut Context<Self>) {
        if self.inspected != what {
            let show = what.is_some();
            self.inspected = what;
            cx.emit(if show { AppEvent::Picked } else { AppEvent::Status });
            cx.notify();
        }
    }

    /// Every loaded recording, the active one first.
    pub fn recordings(&self) -> impl Iterator<Item = &Recording> {
        self.recording.iter().chain(self.loaded.iter())
    }

    /// Unloads the recording at `path` (`None`: the active one). Its views stay in the session
    /// document; closing the active one switches to the last loaded, or to no recording.
    pub fn close_recording(&mut self, path: Option<&Path>, cx: &mut Context<Self>) {
        let active = self.recording.as_ref().is_some_and(|r| path.is_none() || r.path.as_deref() == path);
        if !active {
            self.loaded.retain(|r| r.path.as_deref() != path);
            cx.emit(AppEvent::RecordingChanged);
            return;
        }
        let closed = self.recording.take().map(|r| r.name).unwrap_or_default();
        if let Some(next) = self.loaded.pop() {
            self.install(next, cx);
        } else {
            self.reset_recording_state(1.0);
            cx.emit(AppEvent::RecordingChanged);
        }
        self.set_status(format!("Closed {closed}"), cx);
    }

    pub fn set_workspace(&mut self, workspace: Workspace, cx: &mut Context<Self>) {
        if self.workspace != workspace {
            self.workspace = workspace;
            self.save_session();
            cx.emit(AppEvent::WorkspaceChanged);
        }
    }

    /// Views of `source` look at `focus_sec`: its backend builds the min/max pyramid there first
    /// (the build starts on the first call; later calls move the focus). Progress is followed
    /// once per source and emitted as [`AppEvent::PyramidProgress`].
    pub fn focus_pyramid(&mut self, source: &str, focus_sec: f64, cx: &mut Context<Self>) {
        let Some(sources) = self.sources().cloned() else { return };
        let ds = sources.get(source);
        let signal = ds.signal().clone();
        let progress = signal.progress();
        if progress.done >= progress.total {
            return;
        }
        if !self.pyramids.contains_key(source) {
            self.pyramids.insert(source.to_string(), (progress.done, progress.total));
            self.pyramid_clock.insert(source.to_string(), (Instant::now(), progress.done));
            let (tx, mut rx) = crate::data::channel::unbounded::<Progress>();
            let id = source.to_string();
            cx.spawn(async move |this, cx| {
                while let Ok(mut p) = rx.recv().await {
                    // The newest of what came meanwhile: one redraw
                    while let Some(newer) = rx.try_recv() {
                        p = newer;
                    }
                    let alive = this.update(cx, |s, cx| {
                        if let Some(entry) = s.pyramids.get_mut(&id) {
                            let was_building = entry.0 < entry.1;
                            *entry = (p.done, p.total);
                            if was_building && p.done >= p.total {
                                s.overview_finished(&id, cx);
                            }
                            cx.emit(AppEvent::PyramidProgress(id.clone()));
                        }
                    });
                    if alive.is_err() {
                        break;
                    }
                }
            })
            .detach();
            signal.watch(Arc::new(move |p| {
                let _ = tx.try_send(p);
            }));
        }
        let focus = ((focus_sec - ds.start_time_sec) * ds.sample_rate).max(0.0) as u64;
        signal.focus(focus);
    }

    /// Seconds an "Overview ready" notice stays.
    const READY_NOTICE_SEC: f64 = 6.0;

    /// Source `id`'s overview has just finished: say so for a few seconds.
    pub(super) fn overview_finished(&mut self, id: &str, cx: &mut Context<Self>) {
        let took = self.pyramid_clock.get(id).map_or(0.0, |(t0, _)| t0.elapsed().as_secs_f64());
        self.pyramid_ready = Some((id.to_string(), took, Instant::now()));
        // Redraw once the notice is over, so it goes
        cx.spawn(async move |this, cx| {
            cx.background_executor().timer(std::time::Duration::from_secs_f64(Self::READY_NOTICE_SEC + 0.1)).await;
            let _ = this.update(cx, |s, cx| {
                if s.pyramid_ready
                    .as_ref()
                    .is_some_and(|(_, _, at)| at.elapsed().as_secs_f64() >= Self::READY_NOTICE_SEC)
                {
                    s.pyramid_ready = None;
                    cx.emit(AppEvent::PyramidProgress(String::new()));
                }
            });
        })
        .detach();
    }

    /// The default source's overview while it builds: (fraction built, seconds left once the
    /// rate is known).
    pub fn pyramid_status(&self) -> Option<(f64, Option<f64>)> {
        let id = &self.sources()?.default_entry().id;
        let &(done, total) = self.pyramids.get(id)?;
        if done >= total || total == 0 {
            return None;
        }
        let left = self.pyramid_clock.get(id).and_then(|&(t0, from)| {
            let elapsed = t0.elapsed().as_secs_f64();
            // A rate from a few seconds of building, not the first jump
            (elapsed >= 3.0 && done > from).then(|| (total - done) as f64 * elapsed / (done - from) as f64)
        });
        Some((done as f64 / total as f64, left))
    }

    /// `Overview 19 % · 2 min 10 s left` while the default source's overview builds, then
    /// `Overview ready · built in 3 min 04 s` for a few seconds.
    pub fn pyramid_label(&self) -> Option<String> {
        if let Some((fraction, left)) = self.pyramid_status() {
            let percent = (fraction * 100.0).floor().min(99.0);
            return Some(match left {
                Some(sec) => format!("Overview {percent:.0} % · {} left", duration(sec.max(1.0))),
                None => format!("Overview {percent:.0} %"),
            });
        }
        let (id, took, at) = self.pyramid_ready.as_ref()?;
        (at.elapsed().as_secs_f64() < Self::READY_NOTICE_SEC
            && self.sources().is_some_and(|s| s.default_entry().id == *id))
        .then(|| {
            if *took >= 1.0 {
                format!("Overview ready · built in {}", duration(*took))
            } else {
                "Overview ready".to_string()
            }
        })
    }

    /// What the overview label's tooltip explains: what the overview is, how far, where it is
    /// built, how fast, and whether it is kept for next time.
    pub fn pyramid_detail(&self) -> Option<String> {
        let sources = self.sources()?;
        let e = sources.default_entry();
        let (fraction, _) = self.pyramid_status()?;
        let info = sources.get(&e.id).signal().info().clone();
        let total_sec = info.samples as f64 / info.sample_rate_hz().max(1e-9);
        let (where_, kept) = if crate::platform::remote::runs_alone() {
            (
                "in this browser (nothing is uploaded)",
                "kept in this browser once complete: the next open of these files is instant",
            )
        } else if cfg!(target_family = "wasm") {
            ("on the server", "kept by the server next to the recording")
        } else {
            ("on this computer", "kept next to the recording when its folder can be written")
        };
        let mut lines = vec![
            "Zoomed-out views fill in as the overview is built, nearest what you look at first; zoomed-in views read the recording directly.".to_string(),
            format!("Built: {} of {} ({:.0} %).", duration(fraction * total_sec), duration(total_sec), fraction * 100.0),
            format!("Where: {where_}."),
        ];
        if let Some(&(t0, from)) = self.pyramid_clock.get(&e.id) {
            let elapsed = t0.elapsed().as_secs_f64();
            let done = (fraction * info.samples as f64) as u64;
            if elapsed >= 3.0 && done > from {
                let bytes = (done - from) as f64 * info.channel_count() as f64 * info.format.bytes() as f64;
                lines.push(format!("Speed: {:.0} MB/s of samples.", bytes / elapsed / 1e6));
            }
        }
        lines.push(format!("It is {kept}."));
        Some(lines.join("\n"))
    }

    /// Which of `columns` equal parts of the default source have their overview, while it builds
    /// (`None` once complete): the band under the timeline.
    pub fn pyramid_built(&self, columns: usize) -> Option<Vec<bool>> {
        self.pyramid_status()?;
        let sources = self.sources()?;
        Some(sources.get(&sources.default_entry().id).signal().built(columns))
    }
}

/// The recording a project file (`project.dspk.json`) opens: the newest converted recording it
/// lists (kind `recording`), else its first data file. `None` when `path` is not a project file.
#[cfg(not(target_family = "wasm"))]
pub fn project_recording(path: &std::path::Path) -> Option<PathBuf> {
    use kitchen_shell::project::{ProjectFile, ProjectLayout};
    let name = path.file_name()?.to_str()?;
    if !(name.starts_with("project.") && name.ends_with(".json")) {
        return None;
    }
    let layout = ProjectLayout::new(path.parent()?, "dspk");
    let project = ProjectFile::read(&layout)?;
    project
        .results_of(&layout, "recording")
        .pop()
        .or_else(|| project.data.first().map(|d| ProjectFile::resolve(&layout, &d.path)))
        .filter(|p| p.exists())
}

#[cfg(all(test, not(target_family = "wasm")))]
mod project_file_tests {
    use kitchen_shell::project::{DataFile, ProjectFile, ProjectLayout, ResultFile};

    use super::project_recording;

    #[test]
    fn a_project_file_opens_its_converted_recording_else_its_data() {
        let dir = std::env::temp_dir().join(format!("dspk-project-file-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("rec.nwb.zarr")).unwrap();
        std::fs::write(dir.join("rec.bin"), [0u8; 8]).unwrap();
        let layout = ProjectLayout::new(&dir, "dspk");
        let data = DataFile { path: dir.join("rec.bin"), bytes: 8, quick_sha256: None };
        ProjectFile::record_data(&layout, data, "test").unwrap();
        let file = layout.project_file();
        assert!(file.ends_with("project.dspk.json"));
        assert_eq!(project_recording(&file), Some(dir.join("rec.bin")), "its data");
        let converted = ResultFile {
            path: dir.join("rec.nwb.zarr"),
            kind: "recording".into(),
            from: vec![dir.join("rec.bin")],
            made_by: "test".into(),
            created_unix: 1,
        };
        ProjectFile::record_result(&layout, converted, "test").unwrap();
        assert_eq!(project_recording(&file), Some(dir.join("rec.nwb.zarr")), "the converted one first");
        // Relative paths: the folder moves as one
        let text = std::fs::read_to_string(&file).unwrap();
        assert!(text.contains("\"rec.nwb.zarr\"") && !text.contains(&dir.display().to_string()), "{text}");
        assert_eq!(project_recording(&dir.join("rec.bin")), None, "not a project file");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
