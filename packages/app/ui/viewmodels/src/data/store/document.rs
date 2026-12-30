use super::*;

/// What runs once a session document is read ([`Store::switch_document`]).
pub type Loaded = Box<dyn FnOnce(&mut Store, &mut Context<Store>)>;

impl Store {
    // ------------------------------------------------------------------------
    // Session document (one code path for the UI and an agent)
    // ------------------------------------------------------------------------

    /// Loads the session document at `path`, one that is no project's or whose folder no core can
    /// work in (a project's: [`Self::open_session`]). An unreadable one is reported and replaced by
    /// an empty one when first saved. The file is followed: edits made outside the app (an agent)
    /// are applied as they land. The file is read off the UI thread, first when attached, then
    /// every [`DOCUMENT_POLL`] while it changes; only its text crosses to the UI thread.
    pub fn attach_document(&mut self, path: PathBuf, cx: &mut Context<Self>) {
        self.switch_document(path, None, cx);
    }

    /// The session document of the project `recording` is in (the folder,
    /// `knowledge/kitchen/07-project-folder.md`): `.dspk/session.json`, with `project.dspk.json`
    /// beside the data naming the recording and listing its results and `.dspk/.gitignore` keeping the cache out of git. A
    /// session kept beside the recording, or in the cache by an earlier version, moves there
    /// once. A folder the app cannot write keeps it in the recording's cache folder. Not in a
    /// browser.
    #[cfg(not(target_family = "wasm"))]
    pub fn session_file_of(recording: &Path) -> Option<PathBuf> {
        use kitchen_shell::project::{DataFile, ProjectFile, ProjectLayout};
        let project = crate::data::jobs::project_of(recording);
        let cache = dspk::view::cache_dir(recording);
        kitchen_shell::python_env::set_project(Some(project.root.clone()));
        if project.writable() && project.ensure().is_ok() {
            let file = project.session_file();
            for old in [project.root.join("session.json"), cache.join("session.json")] {
                if ProjectLayout::adopt(&old, &file).unwrap_or(false) {
                    tracing::info!("session moved to {}", file.display());
                }
            }
            let bytes = std::fs::metadata(recording).map(|m| if m.is_dir() { 0 } else { m.len() }).unwrap_or(0);
            let data = DataFile { path: recording.to_path_buf(), bytes, quick_sha256: None };
            if let Err(e) = ProjectFile::record_data(&project, data, concat!("dspk ", env!("CARGO_PKG_VERSION"))) {
                tracing::warn!("{}: {e}", project.project_file().display());
            }
            // What dspk derives (epochs, event sets, notes) beside the recording, once it exists
            let derived = crate::data::derived::derived_store(recording);
            if derived.is_dir() {
                crate::data::jobs::record_result(recording, &derived, "derived");
            }
            return Some(file);
        }
        std::fs::create_dir_all(&cache).ok()?;
        Some(cache.join("session.json"))
    }

    /// The session document's file, if one is attached.
    pub fn document_file(&self) -> Option<&Path> {
        self.doc_path.as_deref()
    }

    /// Makes `path` the session document (the one before stays as written; undo starts again),
    /// then runs `then` once it is read.
    pub(super) fn switch_document(&mut self, path: PathBuf, then: Option<Loaded>, cx: &mut Context<Self>) {
        self.leave_document(cx);
        self.attach_document_then(path, then, cx);
    }

    /// Lets the document go: it stays as written, a project's once its core has the last edits.
    pub(super) fn leave_document(&mut self, cx: &mut Context<Self>) {
        self.save_document();
        self.history.clear();
        self.future.clear();
        self._doc_watch = None;
        #[cfg(not(target_family = "wasm"))]
        self.leave_project(cx);
        #[cfg(target_family = "wasm")]
        let _ = cx;
    }

    /// The session document to keep, and what to do once it is read.
    pub(super) fn attach_document_then(&mut self, path: PathBuf, then: Option<Loaded>, cx: &mut Context<Self>) {
        self.doc_path = Some(path.clone());
        self._doc_watch = Some(cx.spawn(async move |this, cx| {
            let first = read_in_background(&path, cx).await;
            let attached = this.update(cx, |s, cx| {
                match first {
                    Ok(text) => match SessionDoc::from_json(&text) {
                        Ok(doc) => {
                            s.doc = Arc::new(doc);
                            s.doc_text = text;
                        }
                        Err(e) => tracing::warn!("{}: {e}", path.display()),
                    },
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                    Err(e) => tracing::warn!("{}: {e}", path.display()),
                }
                cx.emit(AppEvent::Document(Changed::Views));
                if let Some(then) = then {
                    then(s, cx);
                }
                cx.notify();
            });
            if attached.is_err() {
                return;
            }
            watch_file(this, path, cx, Self::document_file_changed).await;
        }));
    }

    /// Applies an edit of the document file made outside the app.
    pub(super) fn document_file_changed(&mut self, text: String, cx: &mut Context<Self>) {
        if text.is_empty() || text == self.doc_text {
            return;
        }
        self.doc_text = text;
        match SessionDoc::from_json(&self.doc_text) {
            Ok(doc) if doc != *self.doc => {
                let before = std::mem::replace(&mut self.doc, Arc::new(doc));
                for change in diff(&before, &self.doc) {
                    self.changed(&change, cx);
                    cx.emit(AppEvent::Document(change));
                }
                self.set_status("Session updated from its file", cx);
            }
            Ok(_) => {}
            Err(e) => self.set_status(format!("Session file not applied: {e}"), cx),
        }
    }

    /// Runs a command on the session document, saves it and emits what changed. A project's is
    /// changed at once here, then in its core; one the core refuses goes back, and the status says
    /// why.
    pub fn execute(&mut self, cmd: SessionCommand, cx: &mut Context<Self>) -> Result<Changed, CommandError> {
        #[cfg(not(target_family = "wasm"))]
        if self.projects.is_opening() {
            let why = CommandError::Invalid("The session is still being read: do it again in a moment".into());
            self.set_status(why.to_string(), cx);
            return Err(why);
        }
        #[cfg(not(target_family = "wasm"))]
        let sent = self.in_core().then(|| cmd.clone());
        let before = self.doc.clone();
        let result = apply(Arc::make_mut(&mut self.doc), cmd);
        match &result {
            Ok(_) => {
                #[cfg(not(target_family = "wasm"))]
                let ours = match sent {
                    Some(cmd) => {
                        if before != self.doc {
                            self.send_edit(&before, cmd, cx);
                        }
                        false
                    }
                    None => true,
                };
                #[cfg(target_family = "wasm")]
                let ours = true;
                if ours && before != self.doc {
                    self.history.push(before.clone());
                    if self.history.len() > UNDO_DEPTH {
                        self.history.remove(0);
                    }
                    self.future.clear();
                }
                self.save_document();
                // What the command changed in the views (a graph edit can change several chains)
                for change in diff(&before, &self.doc) {
                    self.changed(&change, cx);
                    cx.emit(AppEvent::Document(change));
                }
                // A chain built in the Pipeline becomes the one shown, while the shown one holds
                // no work yet (the view a recording opens with): Explore then draws it at once
                // (a view whose chain changed, or a new view at the end of one)
                let edited = self.doc.views.iter().find(|v| {
                    !v.ops.is_empty()
                        && self.doc.active_view.as_deref() != Some(v.id.as_str())
                        && before.view(&v.id).is_none_or(|b| b.ops != v.ops)
                });
                let idle = self.doc.active().is_none_or(|a| a.ops.is_empty());
                if let Some(id) = edited.filter(|_| idle).map(|v| v.id.clone()) {
                    let _ = self.execute(SessionCommand::SelectView { view: id }, cx);
                } else if let Some(id) = self.open_recordings_view() {
                    // The shown view is another recording's (the open one's last output was
                    // deleted, then one added again): the open recording's, when it has one
                    let _ = self.execute(SessionCommand::SelectView { view: id }, cx);
                }
            }
            Err(e) => {
                let why = e.to_string();
                self.doc = before.clone();
                self.set_status(why, cx);
            }
        }
        if result.is_ok() && before.epochs != self.doc.epochs {
            self.write_epochs(&before, cx);
        }
        result
    }

    /// A view of the open recording to show instead of the active one, when the active one is
    /// another recording's.
    fn open_recordings_view(&self) -> Option<String> {
        let open = self.recording.as_ref()?.path.as_deref()?;
        if self.doc.active().is_some_and(|v| v.recording.path == open) {
            return None;
        }
        self.doc.views.iter().find(|v| v.recording.path == open).map(|v| v.id.clone())
    }

    /// The active view when it is the open recording's (or no recording is open): what Processing
    /// edits. Another recording's view is not the open one's chain.
    pub fn shown_view(&self) -> Option<&ViewDoc> {
        let v = self.doc.active()?;
        match self.recording.as_ref().and_then(|r| r.path.as_deref()) {
            Some(open) if v.recording.path != open => None,
            _ => Some(v),
        }
    }

    /// Back to the document before the last change (`redo`: forward again).
    pub fn undo(&mut self, redo: bool, cx: &mut Context<Self>) {
        #[cfg(not(target_family = "wasm"))]
        if self.in_core() {
            return self.undo_in_core(redo, cx);
        }
        let next = if redo { self.future.pop() } else { self.history.pop() };
        let Some(doc) = next else {
            self.set_status(if redo { "Nothing to redo" } else { "Nothing to undo" }, cx);
            return;
        };
        let before = std::mem::replace(&mut self.doc, doc);
        if redo {
            self.history.push(before.clone())
        } else {
            self.future.push(before.clone())
        }
        self.save_document();
        for change in diff(&before, &self.doc) {
            self.changed(&change, cx);
            cx.emit(AppEvent::Document(change));
        }
        if before.epochs != self.doc.epochs {
            self.write_epochs(&before, cx);
        }
        self.set_status(if redo { "Redone" } else { "Undone" }, cx);
    }

    /// Writes the epochs file of every recording whose epochs changed (a core writes its own).
    pub(super) fn write_epochs(&mut self, before: &SessionDoc, cx: &mut Context<Self>) {
        #[cfg(not(target_family = "wasm"))]
        if self.in_core() {
            return;
        }
        let of = |d: &SessionDoc, r: &Path| d.epochs.iter().filter(|e| e.recording == r).cloned().collect::<Vec<_>>();
        let mut paths: Vec<PathBuf> =
            before.epochs.iter().chain(&self.doc.epochs).map(|e| e.recording.clone()).collect();
        paths.sort();
        paths.dedup();
        for r in paths {
            let now = of(&self.doc, &r);
            if now == of(before, &r) || !r.exists() {
                continue;
            }
            if let Err(e) = crate::data::epochs::save(&r, &now, self.epochs_home(&r)) {
                self.set_status(format!("Epochs of {} not saved: {e}", dspk_session::paths::short_path(&r)), cx);
            }
        }
    }

    /// The events of `set`, once its table is read ([`Self::add_event_set`], or on opening the
    /// recording).
    pub fn events_of(&self, set: &dspk_session::epoch::EventSetDoc) -> Option<Arc<Vec<crate::data::events::Event>>> {
        self.event_tables.get(&set.table).map(|t| t.events.clone())
    }

    /// The longest event of `set` (s; 0 when its table is not read).
    pub fn longest_event(&self, set: &dspk_session::epoch::EventSetDoc) -> f64 {
        self.event_tables.get(&set.table).map_or(0.0, |t| t.longest_s)
    }

    /// Reads `set`'s table (again) and adds the set to the session, or updates it.
    pub fn add_event_set(&mut self, set: dspk_session::epoch::EventSetDoc, cx: &mut Context<Self>) {
        match crate::data::events::read(&set.table) {
            Ok(events) => {
                self.event_tables.insert(set.table.clone(), EventTable::new(events));
            }
            Err(e) => self.set_status(format!("Events {}: {e}", set.name), cx),
        }
        let _ = self.execute(SessionCommand::SetEventSet { set }, cx);
    }

    /// Every event of set `id` that has an offset becomes an epoch of type `response`, named after
    /// the set (one change: one undo step).
    pub fn epochs_from_events(&mut self, id: &str, cx: &mut Context<Self>) {
        let Some(set) = self.doc.event_sets.iter().find(|s| s.id == id).cloned() else { return };
        let Some(events) = self.events_of(&set) else {
            self.set_status(format!("Events {}: not read", set.name), cx);
            return;
        };
        let epochs: Vec<dspk_session::epoch::EpochDoc> = events
            .iter()
            .filter_map(|e| Some((e.onset_s, e.offset_s?)))
            .filter(|(a, b)| b > a)
            .enumerate()
            .map(|(i, (a, b))| dspk_session::epoch::EpochDoc {
                id: String::new(),
                recording: set.recording.clone(),
                name: format!("{} {}", set.name, i + 1),
                kind: "response".into(),
                start_sec: a,
                end_sec: b,
                notes: String::new(),
            })
            .collect();
        let n = epochs.len();
        if self.execute(SessionCommand::SetEpochs { epochs }, cx).is_ok() {
            self.set_status(format!("{n} epochs from {}", set.name), cx);
        }
    }

    /// Moves the window to the first event of set `id` after the window's centre (wrapping to the
    /// first), and returns its onset.
    pub fn next_event(&mut self, id: &str, cx: &mut Context<Self>) -> Option<f64> {
        let set = self.doc.event_sets.iter().find(|s| s.id == id)?.clone();
        let events = self.events_of(&set)?;
        let (a, w) = (self.timeline.window_start_sec, self.timeline.visible_window_sec);
        let mid = a + w / 2.0;
        let e = events.iter().find(|e| e.onset_s > mid + 1e-9).or_else(|| events.first())?;
        let t = e.onset_s;
        self.set_window(t - w / 2.0, t + w / 2.0, cx);
        Some(t)
    }

    /// Reads what recording `path` brings along off the UI thread: its saved epochs (and those the
    /// file holds itself), the event tables of its derived store and those the session lists. Only
    /// what was read crosses to the UI thread, where the session takes what it lacks.
    pub(super) fn load_extras(&mut self, path: &Path, cx: &mut Context<Self>) {
        // A core takes them into the session itself: left to read is what is drawn
        #[cfg(not(target_family = "wasm"))]
        if self.in_core() {
            return self.read_event_tables(cx);
        }
        let start = self.sources().map_or(0.0, |s| s.get(&s.default_entry().id.clone()).start_time_sec);
        let known: Vec<PathBuf> = self
            .doc
            .event_sets
            .iter()
            .map(|s| s.table.clone())
            .filter(|t| !self.event_tables.contains_key(t))
            .collect();
        let home = self.epochs_home(path);
        let read = cx.background_spawn({
            let path = path.to_path_buf();
            async move { RecordingExtras::read(&path, start, known, home) }
        });
        let path = path.to_path_buf();
        cx.spawn(async move |this, cx| {
            let extras = read.await;
            let _ = this.update(cx, |s, cx| s.apply_extras(&path, extras, cx));
        })
        .detach();
    }

    /// Takes what [`Self::load_extras`] read.
    pub(super) fn apply_extras(&mut self, path: &Path, extras: RecordingExtras, cx: &mut Context<Self>) {
        self.load_epochs(path, extras.epochs, cx);
        for (table, events) in extras.events {
            self.event_tables.insert(table, EventTable::new(events));
        }
        self.load_event_sets(path, extras.tables, cx);
        // The tables of the sets just added
        self.read_event_tables(cx);
        cx.notify();
    }

    /// Reads the tables of the session's event sets that were not read yet.
    pub(super) fn read_event_tables(&mut self, cx: &mut Context<Self>) {
        let tables = self.doc.event_sets.iter().map(|s| s.table.clone());
        let missing = tables.filter(|t| !self.event_tables.contains_key(t)).collect();
        self.read_tables(missing, |_, _| {}, cx);
    }

    /// Reads event `tables` (again) off the UI thread, then does `then`.
    pub(super) fn read_tables(
        &mut self,
        tables: Vec<PathBuf>,
        then: impl FnOnce(&mut Self, &mut Context<Self>) + 'static,
        cx: &mut Context<Self>,
    ) {
        if tables.is_empty() {
            return then(self, cx);
        }
        let read = cx.background_spawn(async move {
            let read = |table: PathBuf| match crate::data::events::read(&table) {
                Ok(events) => Some((table, events)),
                Err(e) => {
                    tracing::warn!("{}: {e}", table.display());
                    None
                }
            };
            tables.into_iter().filter_map(read).collect::<Vec<_>>()
        });
        cx.spawn(async move |this, cx| {
            let read = read.await;
            let _ = this.update(cx, |s, cx| {
                for (table, events) in read {
                    s.event_tables.insert(table, EventTable::new(events));
                }
                then(s, cx);
                cx.emit(AppEvent::Document(Changed::Timeline));
                cx.notify();
            });
        })
        .detach();
    }

    /// The event sets in `path`'s derived store (`tables`, read off the UI thread) that the
    /// session does not list yet.
    pub(super) fn load_event_sets(&mut self, path: &Path, tables: Vec<PathBuf>, cx: &mut Context<Self>) {
        for table in tables {
            if self.doc.event_sets.iter().any(|s| s.table == table) {
                continue;
            }
            let name = table.file_stem().map_or_else(String::new, |s| s.to_string_lossy().into_owned());
            let set = dspk_session::epoch::EventSetDoc::new(path.to_path_buf(), name, table);
            // Its table came with `tables`; one that could not be read is read again, to say why
            if self.event_tables.contains_key(&set.table) {
                let _ = self.execute(SessionCommand::SetEventSet { set }, cx);
            } else {
                self.add_event_set(set, cx);
            }
        }
    }

    /// The epochs saved next to `path` and those the file holds (`found`, read off the UI thread)
    /// that the session does not have yet.
    pub(super) fn load_epochs(
        &mut self,
        path: &Path,
        found: Result<Vec<dspk_session::epoch::EpochDoc>, String>,
        cx: &mut Context<Self>,
    ) {
        let found = match found {
            Ok(found) => found,
            Err(e) => {
                self.set_status(format!("Epochs of {}: {e}", dspk_session::paths::short_path(&path)), cx);
                Vec::new()
            }
        };
        let new = dspk_session::epoch::lacking(&self.doc.epochs, found);
        if !new.is_empty() {
            let _ = self.execute(SessionCommand::SetEpochs { epochs: new }, cx);
        }
    }

    /// Opens a floating window (one of each kind and target).
    pub fn open_floating(&mut self, f: Floating, cx: &mut Context<Self>) {
        self.floating.retain(|x| {
            std::mem::discriminant(x) != std::mem::discriminant(&f)
                || matches!((x, &f), (Floating::Metadata { path: a, .. }, Floating::Metadata { path: b, .. }) if a != b)
        });
        self.floating.push(f);
        cx.emit(AppEvent::Floating);
        cx.notify();
    }

    pub fn close_floating(&mut self, index: usize, cx: &mut Context<Self>) {
        if index < self.floating.len() {
            self.floating.remove(index);
            cx.emit(AppEvent::Floating);
            cx.notify();
        }
    }

    /// Writes the session document off the UI thread, once it stops changing
    /// ([`crate::data::writer`]).
    pub(super) fn save_document(&mut self) {
        // A core writes its own
        #[cfg(not(target_family = "wasm"))]
        if self.in_core() || self.projects.is_opening() {
            return;
        }
        let Some(path) = &self.doc_path else { return };
        let text = self.doc.to_json();
        if text == self.doc_text {
            return;
        }
        crate::data::writer::write_later(path.clone(), text.clone().into_bytes());
        self.doc_text = text;
        #[cfg(not(target_family = "wasm"))]
        self.prune_chains();
    }

    /// Deletes the open recording's caches of chains no view uses any more, off the UI thread, when
    /// the chains kept changed since the last time.
    #[cfg(not(target_family = "wasm"))]
    pub(super) fn prune_chains(&mut self) {
        let Some(rec) = self.recording.as_ref().and_then(|r| r.path.clone()) else { return };
        let keep: Vec<String> =
            self.doc.views.iter().map(|v| v.drv_id.clone().unwrap_or_else(|| v.id.clone())).collect();
        let now = (rec, keep);
        if self.pruned.as_ref() == Some(&now) {
            return;
        }
        self.pruned = Some(now.clone());
        let _ = std::thread::Builder::new().name("dspk-prune".into()).spawn(move || {
            let freed = dspk_pipeline::view::DrvCache::prune_session(&now.0, &now.1);
            if freed > 0 {
                tracing::info!("freed {} MB of caches of removed chains", freed >> 20);
            }
        });
    }

    /// A view of `path`'s `source` (the active one if it shows it; else the first; else a new one).
    pub(super) fn ensure_view(&mut self, path: &Path, source: &str, cx: &mut Context<Self>) {
        let shows = |v: &ViewDoc| v.recording.path == path && v.recording.source.as_deref().unwrap_or(source) == source;
        if !self.doc.active().is_some_and(shows) {
            if let Some(id) = self.doc.views.iter().find(|v| shows(v)).map(|v| v.id.clone()) {
                let _ = self.execute(SessionCommand::SelectView { view: id }, cx);
            } else {
                let recording = RecordingRef {
                    path: path.to_path_buf(),
                    source: Some(source.to_string()),
                    channels: None,
                    start_sec: None,
                    end_sec: None,
                };
                let _ = self.execute(SessionCommand::OpenView { recording, name: None }, cx);
            }
        }
        // The previews of every view of this recording, and the active view's channels
        let ids: Vec<String> = self.doc.views.iter().map(|v| v.id.clone()).collect();
        for id in ids {
            self.rebuild_preview(&id, cx);
        }
        self.apply_active_view(cx);
    }
}
