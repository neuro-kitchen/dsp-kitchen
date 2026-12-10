use super::*;

impl Store {
    // ------------------------------------------------------------------------
    // Theme
    // ------------------------------------------------------------------------

    /// Plot colours: dark with the dark theme, or when the user keeps plots dark.
    pub fn palette(&self) -> Palette {
        Palette::of(self.dark || self.session.dark_plots)
    }

    /// Whether the app is drawn dark now (the user's choice or the system's).
    pub fn is_dark(&self) -> bool {
        self.dark
    }

    /// The theme the app is drawn with now.
    pub fn set_dark(&mut self, dark: bool, cx: &mut Context<Self>) {
        let before = self.palette();
        self.dark = dark;
        if self.palette() != before {
            cx.emit(AppEvent::PaletteChanged);
        }
    }

    /// The user's theme choice (`None`: follow the system), saved.
    pub fn set_theme_choice(&mut self, dark: Option<bool>, cx: &mut Context<Self>) {
        self.session.dark = dark;
        self.save_session();
        cx.notify();
    }

    /// The accent the user picked (`None`: lime), saved. The caller applies the look
    /// (`DspApp::apply_theme`).
    pub fn set_accent(&mut self, accent: Option<kitchen_ui::Rgb>, cx: &mut Context<Self>) {
        self.session.accent = accent;
        self.save_session();
        cx.notify();
    }

    /// The servers the user works with (Settings), saved.
    pub fn set_servers(&mut self, servers: Vec<crate::data::remote::ServerProfile>, cx: &mut Context<Self>) {
        crate::data::remote::set_profiles(&servers);
        self.session.servers = servers;
        self.save_session();
        cx.notify();
    }

    /// Where results fetched from servers go (`None`: the default), saved.
    pub fn set_results_dir(&mut self, dir: Option<std::path::PathBuf>, cx: &mut Context<Self>) {
        self.session.results_dir = dir;
        self.save_session();
        cx.notify();
    }

    /// Whether the last recording opens at start, saved.
    pub fn set_reopen_last(&mut self, on: bool, cx: &mut Context<Self>) {
        self.session.reopen_last = on;
        self.save_session();
        cx.notify();
    }

    /// Forgets `path` from the recent lists (`None`: all of them), saved. The files stay.
    pub fn forget_recent(&mut self, path: Option<&std::path::Path>, cx: &mut Context<Self>) {
        match path {
            Some(p) => self.session.forget_recent(p),
            None => self.session.clear_recent(),
        }
        self.save_session();
        cx.notify();
    }

    /// The RAM the app may keep (`None`: automatic), applied now and saved.
    pub fn set_memory(&mut self, memory: Option<u64>, cx: &mut Context<Self>) {
        self.session.memory = memory;
        crate::data::settings::apply_memory(memory);
        self.save_session();
        cx.notify();
    }

    /// The compute runtime for the next start (`None`: the first compiled in), saved.
    pub fn set_runtime(&mut self, runtime: Option<String>, cx: &mut Context<Self>) {
        self.session.runtime = runtime;
        self.save_session();
        cx.notify();
    }

    pub fn set_dark_plots(&mut self, on: bool, cx: &mut Context<Self>) {
        let before = self.palette();
        self.session.dark_plots = on;
        self.save_session();
        if self.palette() != before {
            cx.emit(AppEvent::PaletteChanged);
        }
        cx.notify();
    }

    pub fn sources(&self) -> Option<&Arc<SourceSet>> {
        self.recording.as_ref().map(|r| &r.sources)
    }

    /// At the first launch, says how to avoid the slow first run.
    pub fn suggest_tuning_once(&mut self, cx: &mut Context<Self>) {
        if !self.session.tune_suggested {
            self.session.tune_suggested = true;
            self.save_session();
            self.set_status(
                "First run on this device? File → Tune this device makes first runs and previews faster",
                cx,
            );
        }
    }

    /// Keeps the preferences in `path` (`settings.toml`): written now when the file is missing
    /// (with what an older `workbench.json` held), written at every change made in the app, and
    /// applied when the file is edited outside.
    pub fn attach_settings(&mut self, path: PathBuf, cx: &mut Context<Self>) {
        self.settings_path = Some(path.clone());
        self._settings_watch = Some(cx.spawn(async move |this, cx| {
            let first = read_in_background(&path, cx).await.unwrap_or_default();
            if this
                .update(cx, |s, _| {
                    s.settings_text = first;
                    s.save_settings();
                })
                .is_err()
            {
                return;
            }
            let mut seen = modified(&path);
            loop {
                cx.background_executor().timer(DOCUMENT_POLL).await;
                let now = cx.background_spawn({
                    let path = path.clone();
                    async move { modified(&path) }
                });
                let now = now.await;
                if now == seen {
                    continue;
                }
                seen = now;
                let text = read_in_background(&path, cx).await.unwrap_or_default();
                if this.update(cx, |s, cx| s.settings_file_changed(text, cx)).is_err() {
                    break;
                }
            }
        }));
    }

    /// Applies an edit of `settings.toml` made outside the app.
    pub(super) fn settings_file_changed(&mut self, text: String, cx: &mut Context<Self>) {
        if text.is_empty() || text == self.settings_text {
            return;
        }
        self.settings_text = text;
        match crate::data::settings::Settings::parse(&self.settings_text) {
            Ok((settings, notices)) => {
                let before = self.palette();
                settings.apply_to(&mut self.session);
                if self.palette() != before {
                    cx.emit(AppEvent::PaletteChanged);
                }
                cx.emit(AppEvent::SettingsChanged);
                self.set_status(
                    notices.into_iter().next().unwrap_or_else(|| "Settings applied from settings.toml".into()),
                    cx,
                );
                cx.notify();
            }
            Err(e) => self.set_status(format!("Settings not applied: {e}"), cx),
        }
    }

    /// Whether the preferences are kept in a file (not with `--no-session`, nor in tests).
    pub fn has_settings_file(&self) -> bool {
        self.settings_path.is_some()
    }

    /// Writes `settings.toml` off the UI thread, once it stops changing ([`crate::data::writer`]).
    pub(super) fn save_settings(&mut self) {
        let Some(path) = &self.settings_path else { return };
        let text = crate::data::settings::Settings::from_session(&self.session).write_into(&self.settings_text);
        if text == self.settings_text && !self.settings_text.is_empty() {
            return;
        }
        crate::data::writer::write_later(path.clone(), text.clone().into_bytes());
        self.settings_text = text;
    }

    /// Writes the session's preferences off the UI thread, once they stop changing (a dragged
    /// panel edge, a run of dock toggles: one write).
    pub(super) fn save_session(&mut self) {
        self.save_settings();
        self.session.workspace = self.workspace;
        if let Some(path) = &self.session_path {
            match serde_json::to_vec_pretty(&self.session) {
                Ok(bytes) => crate::data::writer::write_later(path.clone(), bytes),
                Err(e) => tracing::warn!("could not save the session: {e}"),
            }
        }
    }

    pub fn set_explore_docks(&mut self, left: bool, right: bool, bottom: bool) {
        let ex = &mut self.session.explore;
        if (ex.left_open, ex.right_open, ex.bottom_open) != (left, right, bottom) {
            ex.left_open = left;
            ex.right_open = right;
            ex.bottom_open = bottom;
            self.save_session();
        }
    }

    /// The panel shown on the right side bar (saved).
    /// A resizable panel's size (`default` until the user drags it).
    pub fn panel_width(&self, key: &str, default: f32) -> f32 {
        self.session.panel_widths.get(key).copied().unwrap_or(default)
    }

    /// Whether a side panel shows (`true` until the user hides it).
    pub fn panel_open(&self, key: &str) -> bool {
        self.session.panel_open.get(key).copied().unwrap_or(true)
    }

    pub fn set_panel_open(&mut self, key: &str, open: bool, cx: &mut Context<Self>) {
        self.session.panel_open.insert(key.to_string(), open);
        self.save_session();
        cx.notify();
    }

    /// Adds folder `dir` to server `server`'s favorites, or takes it out.
    pub fn toggle_server_favorite(&mut self, server: &str, dir: &str, cx: &mut Context<Self>) {
        let list = self.session.server_favorites.entry(server.to_string()).or_default();
        match list.iter().position(|d| d == dir) {
            Some(i) => {
                list.remove(i);
            }
            None => list.push(dir.to_string()),
        }
        self.save_session();
        cx.notify();
    }

    pub fn set_panel_width(&mut self, key: &str, width: f32, cx: &mut Context<Self>) {
        if self.session.panel_widths.get(key) != Some(&width) {
            self.session.panel_widths.insert(key.to_string(), width);
            self.save_session();
            cx.notify();
        }
    }

    pub fn set_explore_right(&mut self, key: &str) {
        if self.session.explore.right_panel != key {
            self.session.explore.right_panel = key.to_string();
            self.save_session();
        }
    }

    /// A plugin's own state changed (its panels redraw; views do not).
    pub fn plugin_changed(&mut self, cx: &mut Context<Self>) {
        cx.emit(AppEvent::PluginChanged);
        cx.notify();
    }

    pub fn set_explore_views(&mut self, views: Vec<crate::data::preferences::SavedTimeView>) {
        if self.session.explore.views != views {
            self.session.explore.views = views;
            self.save_session();
        }
    }

    #[allow(dead_code)] // Curation (parked) opens sortings
    pub fn push_recent_sorting(&mut self, path: &Path) {
        self.session.push_recent_sorting(path);
        self.save_session();
    }

    #[allow(dead_code)] // set by spike extraction, which this branch does not run yet
    pub fn set_events(&mut self, events: Arc<SpikeEventStore>, cx: &mut Context<Self>) {
        if let Some(rec) = &mut self.recording {
            rec.events = events;
            cx.emit(AppEvent::WindowMoved);
        }
    }

    /// Records the compute device found at start (the status bar and Settings › Compute show it).
    pub fn set_device(&mut self, device: crate::data::device::DeviceInfo, cx: &mut Context<Self>) {
        self.device = Some(device);
        cx.emit(AppEvent::Status);
        cx.notify();
    }

    pub fn set_status(&mut self, text: impl Into<String>, cx: &mut Context<Self>) {
        let msg = text.into();
        if !msg.is_empty() && self.notifications.first().map(String::as_str) != Some(msg.as_str()) {
            self.notifications.insert(0, msg.clone());
            self.notifications.truncate(30);
            if !self.notifications_open {
                self.unread_notifications = self.unread_notifications.saturating_add(1);
            }
        }
        self.status = msg;
        cx.emit(AppEvent::Status);
    }

    /// Toggles the bottom-right notification history popover and marks items read.
    pub fn toggle_notifications(&mut self, cx: &mut Context<Self>) {
        self.notifications_open = !self.notifications_open;
        if self.notifications_open {
            self.unread_notifications = 0;
        }
        cx.emit(AppEvent::Status);
        cx.notify();
    }

    pub fn clear_notifications(&mut self, cx: &mut Context<Self>) {
        self.notifications.clear();
        self.unread_notifications = 0;
        cx.emit(AppEvent::Status);
        cx.notify();
    }

    pub fn trigger_export_phy(&mut self, cx: &mut Context<Self>) {
        cx.emit(AppEvent::ExportPhy);
    }

    /// Latest frame's numbers (no event: the status bar observes the store).
    pub fn set_render_info(&mut self, text: String, cx: &mut Context<Self>) {
        if self.render_info != text {
            self.render_info = text;
            cx.notify();
        }
    }
}
