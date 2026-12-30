//! The videos of the open recording: the project's results of kind `video` (a project made by
//! neuro-io's conversion lists its camera files so), and those added with File › Add video….
//!
//! For now a video and its recording **match**: they started together, so the video's clock is
//! the recording's (alignment = identity). Videos that start inside a longer recording, drift,
//! and sync pulses are plan 74 (with the device orchestrator).

use super::*;

/// What a project calls a video among its results.
pub const VIDEO_KIND: &str = "video";

impl Store {
    /// The videos of the open recording (paths on disk), in the order the project lists them.
    pub fn videos(&self) -> &[PathBuf] {
        &self.videos
    }

    /// Reads the videos of `recording`'s project (off the UI thread); [`AppEvent::VideosChanged`]
    /// once known.
    pub(super) fn load_videos(&mut self, recording: &std::path::Path, cx: &mut Context<Self>) {
        #[cfg(not(target_family = "wasm"))]
        {
            let recording = recording.to_path_buf();
            let read = cx.background_spawn({
                let recording = recording.clone();
                async move { videos_of(&recording) }
            });
            cx.spawn(async move |this, cx| {
                let found = read.await;
                let _ = this.update(cx, |s, cx| {
                    // Still the same recording
                    if s.recording.as_ref().and_then(|r| r.path.as_ref()) == Some(&recording) && s.videos != found {
                        s.videos = found;
                        cx.emit(AppEvent::VideosChanged);
                    }
                });
            })
            .detach();
        }
        #[cfg(target_family = "wasm")]
        let _ = (recording, cx);
    }

    /// Adds the video at `path` to the open recording: listed in its project (a result of kind
    /// `video`), shown in Explore. It is taken to match the recording (started together).
    #[cfg(not(target_family = "wasm"))]
    pub fn add_video(&mut self, path: PathBuf, cx: &mut Context<Self>) {
        use kitchen_shell::project::{ProjectFile, ResultFile, unix_now};
        let Some(recording) = self.recording.as_ref().and_then(|r| r.path.clone()) else {
            self.set_status("Open a recording first: a video is added to it", cx);
            return;
        };
        if self.videos.contains(&path) {
            cx.emit(AppEvent::VideosChanged);
            return;
        }
        let layout = crate::data::jobs::project_of(&recording);
        let result = ResultFile {
            path: path.clone(),
            kind: VIDEO_KIND.into(),
            from: vec![recording.clone()],
            made_by: format!("dspk {} (added)", env!("CARGO_PKG_VERSION")),
            created_unix: unix_now(),
        };
        match ProjectFile::record_result(&layout, result, &format!("dspk {}", env!("CARGO_PKG_VERSION"))) {
            Ok(_) => self.set_status(format!("Added {} to the recording", file_label(&path)), cx),
            Err(e) => self.set_status(format!("The video shows, but the project could not list it: {e}"), cx),
        }
        self.videos.push(path);
        cx.emit(AppEvent::VideosChanged);
    }

    /// Takes the video at `path` off the open recording (the file stays; the project forgets it).
    #[cfg(not(target_family = "wasm"))]
    pub fn remove_video(&mut self, path: &std::path::Path, cx: &mut Context<Self>) {
        use kitchen_shell::project::ProjectFile;
        if let Some(recording) = self.recording.as_ref().and_then(|r| r.path.clone()) {
            let layout = crate::data::jobs::project_of(&recording);
            if let Err(e) = ProjectFile::forget_result(&layout, path) {
                self.set_status(format!("The project could not forget the video: {e}"), cx);
            }
        }
        self.videos.retain(|p| p != path);
        cx.emit(AppEvent::VideosChanged);
    }
}

/// The key a video's display is kept by in the session (its file name).
fn display_key(video: &Path) -> String {
    video.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
}

impl Store {
    /// How `video` was last shown in this session (kitchen-views' `VideoDisplay`, as JSON).
    pub fn video_display(&self, video: &Path) -> Option<serde_json::Value> {
        let key = display_key(video);
        #[cfg(not(target_family = "wasm"))]
        if let Some(display) = self.display_now(&key) {
            return Some(display.clone());
        }
        self.doc.videos.get(&key).cloned()
    }

    /// Keeps how `video` is shown with the session.
    pub fn set_video_display(&mut self, video: &Path, display: serde_json::Value, cx: &mut Context<Self>) {
        if self.video_display(video).as_ref() == Some(&display) {
            return;
        }
        let key = display_key(video);
        #[cfg(not(target_family = "wasm"))]
        if self.in_core() {
            return self.display_soon(key, display, cx);
        }
        let _ = cx;
        Arc::make_mut(&mut self.doc).videos.insert(key, display);
        self.save_document();
    }
}

/// The videos `recording`'s project lists that are on disk (a project with no videos, or none:
/// empty).
#[cfg(not(target_family = "wasm"))]
pub fn videos_of(recording: &std::path::Path) -> Vec<PathBuf> {
    use kitchen_shell::project::ProjectFile;
    let layout = crate::data::jobs::project_of(recording);
    let Some(project) = ProjectFile::read(&layout) else { return Vec::new() };
    project
        .results
        .iter()
        .filter(|r| r.kind == VIDEO_KIND)
        .map(|r| ProjectFile::resolve(&layout, &r.path))
        .filter(|p| p.exists())
        .collect()
}

#[cfg(all(test, not(target_family = "wasm")))]
mod tests {
    use kitchen_shell::project::{DataFile, ProjectFile, ProjectLayout, ResultFile};

    #[test]
    fn a_projects_videos_are_its_video_results_on_disk() {
        let dir = std::env::current_dir().unwrap().join(format!("target/dspk-videos-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("rec.zarr")).unwrap();
        std::fs::write(dir.join("cam.mp4"), b"").unwrap();
        let layout = ProjectLayout::new(&dir, "dspk");
        ProjectFile::record_data(&layout, DataFile { path: dir.join("rec.zarr"), bytes: 0, quick_sha256: None }, "t")
            .unwrap();
        for (path, kind) in [("cam.mp4", "video"), ("gone.mp4", "video"), ("s.json", "sorting")] {
            let r = ResultFile {
                path: dir.join(path),
                kind: kind.into(),
                from: vec![],
                made_by: "t".into(),
                created_unix: 0,
            };
            ProjectFile::record_result(&layout, r, "t").unwrap();
        }
        assert_eq!(super::videos_of(&dir.join("rec.zarr")), vec![dir.join("cam.mp4")], "on disk, of kind video");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
