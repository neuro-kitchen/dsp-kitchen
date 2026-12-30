//! The side panels written as scripts (a preview, off until Settings says so): the app's own
//! (`packages/app/panels`) and the user's, in `panels/` beside `settings.toml`, around whichever
//! workspace shows. They work in the open project's core as any client of it, and follow it when
//! another project is opened. Where they are is kept in `layout.json` beside `settings.toml`, or in
//! the project's `.dspk/`. Nothing of them is loaded while the setting is off.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use dspk_app_api::panels::{Host, Panels, values};
use gpui_kit::{App, AppContext as _, Context, Entity, Subscription, Task, WeakEntity};
use kitchen_shell::{LayoutFiles, Shell, layout};

use crate::data::core::{Project, Runtime};
use crate::data::preferences::Session;
use crate::data::store::{AppEvent, Store};

/// The project's folder of the app, `.dspk/`.
const APP: &str = "dspk";

pub(super) struct ScriptPanels {
    store: Entity<Store>,
    shell: WeakEntity<Shell>,
    /// There while the setting is on.
    panels: Option<Entity<Panels>>,
    /// The project they work in, and its folder once its core is there.
    project: Option<Project>,
    folder: Option<PathBuf>,
    /// The core of `project` being opened; another project replaces it.
    opening: Option<Task<()>>,
    _store: [Subscription; 2],
}

/// The user's layout file and panels folder; none where no settings are kept (`--no-session`).
fn own_files(store: &Entity<Store>, cx: &App) -> (Option<PathBuf>, Option<PathBuf>) {
    if store.read(cx).has_settings_file() { (Session::layout_path(), Session::panels_dir()) } else { (None, None) }
}

/// The layout files the frame starts with: none while the setting is off, for a layout may name
/// panels that are not there.
pub(super) fn layout_files(store: &Entity<Store>, cx: &App) -> LayoutFiles {
    let user = if store.read(cx).session.script_panels { own_files(store, cx).0 } else { None };
    LayoutFiles { user, project: None }
}

/// The app's own panels: beside the installed program, else in the source it was built from.
fn app_panels() -> Option<PathBuf> {
    let program = std::env::current_exe().ok();
    let beside = program.as_deref().and_then(Path::parent).map(installed).unwrap_or_default();
    let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../panels");
    beside.into_iter().chain([source]).find(|folder| folder.is_dir())
}

/// Where a package puts them, from the folder `bin` of the program: with it (an archive, Windows),
/// in `share/` (Linux, a wheel), in the bundle (macOS).
fn installed(bin: &Path) -> Vec<PathBuf> {
    ["panels", "../share/dspk-app/panels", "../Resources/panels"].map(|folder| bin.join(folder)).into()
}

impl ScriptPanels {
    /// Follows the setting and the open project for the frame `shell`.
    pub(super) fn new(store: &Entity<Store>, shell: &Entity<Shell>, cx: &mut Context<Self>) -> Self {
        let subs = [
            cx.observe(store, |s: &mut Self, _, cx| s.settle(cx)),
            cx.subscribe(store, |s: &mut Self, _, _: &AppEvent, cx| s.settle(cx)),
        ];
        let mut this = Self {
            store: store.clone(),
            shell: shell.downgrade(),
            panels: None,
            project: None,
            folder: None,
            opening: None,
            _store: subs,
        };
        this.settle(cx);
        this
    }

    fn settle(&mut self, cx: &mut Context<Self>) {
        let store = self.store.read(cx);
        let on = store.session.script_panels;
        let project = Project::open(store.recording.as_ref().and_then(|r| r.path.as_deref()));
        match (on, self.panels.is_some()) {
            (true, false) => self.start(cx),
            (false, true) => self.stop(cx),
            _ => {}
        }
        if on && project != self.project {
            self.follow(project, cx);
        }
    }

    fn start(&mut self, cx: &mut Context<Self>) {
        let Some(shell) = self.shell.upgrade() else { return };
        let (user, own) = own_files(&self.store, cx);
        let mut host = Host::nothing_open(kitchen_shell::people::who).values(values(cx));
        if let Some(folder) = app_panels() {
            host = host.folder(folder);
        }
        if let Some(folder) = own {
            host = host.own_folder(folder);
        }
        // Not in this update: the frame may be the one that asks (its Settings)
        let frame = self.shell.clone();
        cx.defer(move |cx| {
            let _ = frame.update(cx, |s, cx| s.set_layout_files(LayoutFiles { user, project: None }, cx));
        });
        self.panels = Some(Panels::open(host, &shell, cx));
    }

    fn stop(&mut self, cx: &mut Context<Self>) {
        (self.project, self.folder, self.opening) = (None, None, None);
        let (Some(panels), shell) = (self.panels.take(), self.shell.clone()) else { return };
        cx.defer(move |cx| {
            panels.update(cx, |p, cx| p.close(cx));
            let _ = shell.update(cx, |s, cx| s.set_layout_files(LayoutFiles::default(), cx));
        });
    }

    /// Gives the panels the core of `project`, opened off the UI thread.
    fn follow(&mut self, project: Option<Project>, cx: &mut Context<Self>) {
        self.project = project.clone();
        let opened = cx.background_spawn(async move { project.map(|p| p.core()).transpose() });
        self.opening = Some(cx.spawn(async move |this, cx| {
            let opened = opened.await;
            let _ = this.update(cx, |s, cx| {
                let core = opened.unwrap_or_else(|e| {
                    let said = format!("Side panels have no project: {e}");
                    s.store.update(cx, |st, cx| st.set_status(said, cx));
                    None
                });
                let folder = core.as_ref().map(|core| core.folder().to_path_buf());
                // Another recording of the project: the panels go on
                if s.folder == folder {
                    return;
                }
                s.folder = folder.clone();
                if let Some(panels) = &s.panels {
                    let runtime = core.map(|core| -> Arc<dyn Runtime> { core.local().clone() });
                    panels.update(cx, |p, cx| p.set_runtime(runtime, cx));
                }
                let file = folder.map(|folder| layout::project_file(&folder, APP));
                let _ = s.shell.update(cx, |shell, cx| shell.set_project_layout(file, cx));
            });
        }));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_apps_panels_are_found_beside_the_program_or_in_the_source() {
        let dir = std::env::temp_dir().join(format!("dspk-panels-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let found = |bin: &str| installed(&dir.join(bin)).into_iter().find(|folder| folder.is_dir());
        std::fs::create_dir_all(dir.join("bin")).unwrap();
        assert_eq!(found("bin"), None);
        std::fs::create_dir_all(dir.join("share/dspk-app/panels")).unwrap();
        assert!(found("bin").unwrap().ends_with("share/dspk-app/panels"));
        let _ = std::fs::remove_dir_all(&dir);
        // The tests' program has none beside it
        let source = app_panels().unwrap();
        assert!(source.join("units/panel.json").is_file(), "{}", source.display());
    }
}
