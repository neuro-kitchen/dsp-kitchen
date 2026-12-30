//! dsp-kitchen's commands, declared once (kitchen-shell's [`Registry`]): each has an id, a title,
//! an icon, a line saying what it does, a group, a key, when it can run (and why not) and what it
//! does. The menus, the keys, the search (Ctrl+K) and an agent's tools all come from this list.
//!
//! Ids are dotted by area: `file.*`, `edit.*`, `view.*`, `timeline.*`, `process.*`, `help.*`,
//! `remote.*`. Entries that follow what the session holds (recent files, recipes) are menu
//! providers running a command with arguments. The Pipeline's own commands live with it
//! ([`crate::screens::pipeline::KitchenPipeline::commands`], kitchen's `PipelineWorkspace::register`).

use std::rc::Rc;

use gpui_kit::assets::IconName;
use gpui_kit::base::dock::DockPlacement;
use gpui_kit::{App, AppContext as _, Entity, SharedString, WeakEntity, Window};
use kitchen_shell::{CommandSpec, MenuItem, MenuSpec, Registry, Shell};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Value, json};

use crate::data::store::{Store, file_label};
use crate::navigation::route::Workspace;
use crate::screens::explore::ExploreView;
use crate::screens::explore::trace::renderer::TimeViewKind;
use crate::screens::pipeline::catalog::catalog;
use crate::screens::pipeline::kitchen_host::KitchenPipeline;
use crate::ui::recording_picker::Pick;

/// The synthetic recording of the start screen and the File menu: channels, sample rate, seconds.
pub const SYNTHETIC: (usize, f64, f64) = (32, 30_000.0, 300.0);

/// What the commands act on.
#[derive(Clone)]
pub struct Ctx {
    pub store: Entity<Store>,
    /// The frame (set once it exists: commands only run after).
    pub shell: Rc<std::cell::OnceCell<WeakEntity<Shell>>>,
    pub explore: WeakEntity<ExploreView>,
    pub pipeline: WeakEntity<KitchenPipeline>,
    /// Shows or hides the Keyboard & mouse sheet, and About.
    pub toggle_help: Rc<dyn Fn(&mut Window, &mut App)>,
    pub toggle_about: Rc<dyn Fn(&mut Window, &mut App)>,
    /// Opens "Open from server" over the frame.
    pub open_browser: Rc<dyn Fn(&mut Window, &mut App)>,
    /// Opens Devices over the frame (feature `device`).
    pub open_devices: Rc<dyn Fn(&mut Window, &mut App)>,
}

impl Ctx {
    /// Runs `f` on the frame.
    pub fn shell(&self, cx: &mut App, f: impl FnOnce(&mut Shell, &mut gpui_kit::Context<Shell>)) {
        if let Some(s) = self.shell.get().and_then(|w| w.upgrade()) {
            s.update(cx, f);
        }
    }
}

/// The command id of an operation of the catalog (`process.op.bandpass`).
pub fn op_id(label: &str) -> String {
    let slug: String = label.to_lowercase().chars().map(|c| if c.is_ascii_alphanumeric() { c } else { '_' }).collect();
    format!("process.op.{}", slug.split('_').filter(|s| !s.is_empty()).collect::<Vec<_>>().join("_"))
}

/// The workspace ids the frame uses (`shell.workspace.<id>`).
pub fn workspace_id(w: Workspace) -> SharedString {
    w.id().into()
}

/// Asks for a recording (a file, or a folder) and opens it.
pub fn prompt_open(store: &Entity<Store>, pick: Pick, cx: &mut App) {
    let rx = cx.prompt_for_paths(pick.options("Open recording", false, cx));
    let store = store.clone();
    cx.spawn(async move |cx| match rx.await {
        Ok(Ok(Some(paths))) => {
            if let Some(path) = paths.into_iter().next() {
                // A file inside a `.zarr`, a `.meta`: the recording they belong to
                let path = crate::data::opening::recording_of(&path);
                store.update(cx, |s, cx| s.open(path, cx));
            }
        }
        Ok(Err(e)) => store.update(cx, |s, cx| s.set_status(format!("File dialog failed: {e}"), cx)),
        _ => {}
    })
    .detach();
}

/// File › Add video…: video files (or a folder of frames) added to the open recording.
#[cfg(not(target_family = "wasm"))]
pub(crate) fn prompt_add_video(store: &Entity<Store>, cx: &mut App) {
    let rx = cx.prompt_for_paths(Pick::File.options("Add video", true, cx));
    let store = store.clone();
    cx.spawn(async move |cx| {
        if let Ok(Ok(Some(paths))) = rx.await {
            store.update(cx, |s, cx| {
                for path in paths {
                    s.add_video(path, cx);
                }
            });
        }
    })
    .detach();
}

/// What "Open…" (and the palette's "Open folder…") do here: the system's file dialog on a computer; on
/// a page served by `dspk serve`, the server's recordings; on a page on its own, the files the
/// user picks, read by the page's engine.
fn open_command(
    store: &Entity<Store>,
    pick: Pick,
    browser: &Rc<dyn Fn(&mut Window, &mut App)>,
    window: &mut Window,
    cx: &mut App,
) {
    if crate::platform::LOCAL_FILES {
        prompt_open(store, pick, cx);
    } else if crate::platform::remote::runs_alone() {
        pick_page_files(store, window, cx);
    } else {
        browser(window, cx);
    }
}

/// A page on its own: **Open…** asks for a folder (the browser's folder chooser: the only one
/// that lets a page read a `.bin`'s `.meta`, a `.zarr`'s inside, a project's recordings), hands
/// it to the page's engine, then opens the project's recording or the one recording at once;
/// several and no project file ask "Which recording?".
pub fn pick_page_files(store: &Entity<Store>, window: &mut Window, cx: &mut App) {
    let store = store.clone();
    window
        .spawn(cx, async move |cx| {
            let picked = crate::platform::remote::pick_files().await;
            open_picked(&store, picked, cx);
        })
        .detach();
}

/// Opens what was picked or dropped: the one recording at once, several by asking which; a note
/// on the start screen when there is none.
fn open_picked(
    store: &Entity<Store>,
    picked: anyhow::Result<(Vec<String>, Option<String>)>,
    cx: &mut gpui_kit::AsyncWindowContext,
) {
    match picked {
        Ok((recordings, _)) if recordings.len() == 1 => {
            let _ = store.update(cx, |s, cx| {
                s.open_note = None;
                s.open_remote(crate::platform::remote::page_profile(), recordings[0].clone(), cx)
            });
        }
        Ok((recordings, note)) if recordings.is_empty() => {
            // A dialog closed without a choice: no note, nothing to say
            if let Some(note) = note {
                let _ = store.update(cx, |s, cx| {
                    s.open_note = Some(note.clone());
                    s.set_status(note, cx);
                    cx.notify();
                });
            }
        }
        // Several and no project file: "Which recording?" among them (not the server's browser)
        Ok((recordings, _)) => {
            let _ = store.update(cx, |s, cx| {
                s.open_note = None;
                s.ask_which_recording(recordings, cx);
            });
        }
        Err(e) => {
            let _ = store.update(cx, |s, cx| s.set_status(format!("Not opened: {e:#}"), cx));
        }
    }
}

/// A page on its own: what is dropped on the window opens as if picked (a `.zarr` this way needs
/// no browser prompt). A served page opens its server's recordings, so it says so.
#[cfg(target_family = "wasm")]
pub fn open_dropped(store: &Entity<Store>, window: &mut Window, cx: &mut App) {
    use futures_util::StreamExt as _;
    let store = store.clone();
    let mut drops = crate::platform::remote::drops();
    window
        .spawn(cx, async move |cx| {
            while let Some(dropped) = drops.next().await {
                if crate::platform::remote::runs_alone() {
                    let taken = crate::platform::remote::take_dropped(dropped).await;
                    open_picked(&store, taken, cx);
                } else {
                    let _ = store.update(cx, |s, cx| {
                        s.set_status("This page opens its server's recordings: File › Open from server…", cx)
                    });
                }
            }
        })
        .detach();
}

pub use dspk_app_api::commands::run_command;

/// Opens the synthetic recording.
pub fn open_synthetic(store: &Entity<Store>, cx: &mut App) {
    let (ch, rate, dur) = SYNTHETIC;
    store.update(cx, |s, cx| s.open_synthetic(ch, rate, dur, cx));
}

/// Tunes this device in the background, so first runs and previews don't stop to benchmark.
fn tune_device(store: &Entity<Store>, cx: &mut App) {
    store.update(cx, |s, cx| s.set_status("Tuning this device in the background (about a minute on a GPU)…", cx));
    let store = store.clone();
    cx.spawn(async move |cx| {
        let tuned = cx
            .background_spawn(async move {
                let client = dspk_ops::base::ComputeTarget::from_env()
                    .map_err(|e| e.to_string())?
                    .client()
                    .map_err(|e| e.to_string())?;
                dspk_ops::autotune::autotune(&client, &Default::default(), |_, _| {}).map_err(|e| e.to_string())
            })
            .await;
        let text = match tuned {
            Ok(done) => format!("This device is tuned: {} sizes in {:.0} s", done.sizes, done.seconds),
            Err(e) => format!("Could not tune this device: {e}"),
        };
        let _ = store.update(cx, |s, cx| s.set_status(text, cx));
    })
    .detach();
}

fn needs_recording(store: &Entity<Store>) -> impl Fn(&App) -> Result<(), String> + 'static {
    let store = store.clone();
    move |cx| if store.read(cx).recording.is_some() { Ok(()) } else { Err("Open a recording first".into()) }
}

/// A file to open.
#[derive(Deserialize, JsonSchema)]
struct PathArgs {
    /// A recording (a file or a folder).
    path: String,
}

/// A recipe.
#[derive(Deserialize, JsonSchema)]
struct RecipeArgs {
    /// Its name (built in, or of the session).
    name: String,
}

/// Registers dsp-kitchen's commands and menu providers (the Pipeline registers its own).
pub fn register(registry: &Registry, c: &Ctx) {
    let s = &c.store;
    let st = |f: fn(&mut Store, &mut gpui_kit::Context<Store>)| {
        let store = s.clone();
        move |_: &mut Window, cx: &mut App| store.update(cx, f)
    };
    let undo = |redo: bool| {
        let store = s.clone();
        move |_: &mut Window, cx: &mut App| crate::plugin::undo(&store, redo, cx)
    };
    let (o1, o2, o3, o4, o5) = (s.clone(), s.clone(), s.clone(), s.clone(), s.clone());
    #[cfg(not(target_family = "wasm"))]
    let o6 = s.clone();
    let (help, about, browser) = (c.toggle_help.clone(), c.toggle_about.clone(), c.open_browser.clone());
    let (b1, b2) = (browser.clone(), browser.clone());
    let recent = s.clone();
    let mut list = vec![
        // File
        CommandSpec::new("file.open", "Open…", IconName::File, move |w, cx| {
            open_command(&o1, Pick::File, &b1, w, cx)
        })
        .group("File")
        .hint("A recording or a project: a .bin, a .wav, project.dspk.json, or any file inside a .zarr")
        .key("secondary-o"),
        CommandSpec::new("file.open_folder", "Open folder…", IconName::FolderOpen, move |w, cx| {
            open_command(&o2, Pick::Folder, &b2, w, cx)
        })
        .group("File")
        .hint("A .zarr recording, or a project's folder (from the command palette and its key)")
        .key("secondary-alt-o"),
        CommandSpec::with_args::<PathArgs>("file.open_path", "Open a file", IconName::FolderOpen, move |a, _, cx| {
            o3.update(cx, |s, cx| s.open(a.path.into(), cx));
            Ok(Value::Null)
        })
        .group("File")
        .hint("Open a recording by its path"),
        CommandSpec::new("file.open_server", "Open from server…", IconName::Server, move |w, cx| browser(w, cx))
            .group("File")
            .hint("Browse the recordings a dspk server offers"),
        CommandSpec::new("file.synthetic", "Synthetic recording", IconName::AudioWaveform, move |_, cx| {
            open_synthetic(&o4, cx)
        })
        .group("File")
        .hint("32 channels, 5 minutes: to try things out")
        .enabled(|_| {
            if crate::plugin::makes_synthetic() {
                Ok(())
            } else {
                Err("Not in this build yet (it comes with the Synapse plugin)".into())
            }
        }),
        CommandSpec::new("file.tune", "Tune this device", IconName::Gauge, move |_, cx| tune_device(&o5, cx))
            .group("File")
            .hint("Benchmark this GPU once, in the background")
            .enabled(|_| {
                // A page computes in its engine worker or on its server, not where this menu is
                if cfg!(target_family = "wasm") {
                    Err("Not in a browser: the page computes in its engine or on its server".into())
                } else {
                    Ok(())
                }
            }),
        CommandSpec::new("file.clear_recent", "Clear recent", IconName::Trash, st(|s, cx| s.forget_recent(None, cx)))
            .group("File")
            .hint("Forget the recent lists (the files stay)")
            .enabled(move |cx| {
                let s = &recent.read(cx).session;
                if s.recent.is_empty() && s.recent_sortings.is_empty() {
                    Err("Nothing to clear".into())
                } else {
                    Ok(())
                }
            }),
        CommandSpec::new(
            "file.close_recording",
            "Close recording",
            IconName::X,
            st(|s, cx| s.close_recording(None, cx)),
        )
        .group("File")
        .hint("Close the recording shown")
        .enabled(needs_recording(s)),
        // Edit
        CommandSpec::new("edit.undo", "Undo", IconName::Undo2, undo(false))
            .group("Edit")
            .hint("Undo the last change of what is shown: the project, or the sorting being curated")
            .key("secondary-z"),
        CommandSpec::new("edit.redo", "Redo", IconName::Redo2, undo(true))
            .group("Edit")
            .hint("Redo what was undone")
            .key("secondary-shift-z"),
        // Export (Curation)
        CommandSpec::new(
            "curation.export_phy",
            "Export to Phy…",
            IconName::FolderOpen,
            st(|s, cx| s.trigger_export_phy(cx)),
        )
        .group("Export")
        .hint("Write the curated sorting as Phy reads it (spike_clusters.npy, cluster_group.tsv, cluster_info.tsv)")
        .enabled(|_| crate::platform::LOCAL_FILES.then_some(()).ok_or_else(|| "Available in the desktop app".into())),
    ];
    // A video of the open recording (it is taken to match it: started together; plan 74)
    #[cfg(not(target_family = "wasm"))]
    list.push(
        CommandSpec::new("file.add_video", "Add video…", IconName::Camera, move |_, cx| prompt_add_video(&o6, cx))
            .group("File")
            .hint("A camera's video of the open recording (MP4, AVI, MKV, or a folder of frames): shown in Explore on the recording's time")
            .enabled(needs_recording(s)),
    );
    // Real time: dspk devices (feature `device`)
    #[cfg(feature = "device")]
    {
        let devices = c.open_devices.clone();
        list.push(
            CommandSpec::new("file.devices", "Devices…", IconName::Server, move |w, cx| devices(w, cx))
                .group("File")
                .hint("Connect to a dspk device: its state, control, recording, a tap live"),
        );
    }
    // View: the views of Explore and its docks
    let explore = c.explore.clone();
    let add = |kind: TimeViewKind| {
        let (store, explore) = (s.clone(), explore.clone());
        move |_: &mut Window, cx: &mut App| {
            store.update(cx, |s, cx| s.set_workspace(Workspace::Explore, cx));
            let _ = explore.update(cx, |e, cx| e.add_view(kind, cx));
        }
    };
    let dock = |placement: DockPlacement| {
        let (store, explore) = (s.clone(), explore.clone());
        move |window: &mut Window, cx: &mut App| {
            store.update(cx, |s, cx| s.set_workspace(Workspace::Explore, cx));
            let _ = explore.update(cx, |e, cx| e.toggle_dock(placement, window, cx));
        }
    };
    let (d1, d2, f1, f2) = (s.clone(), s.clone(), s.clone(), s.clone());
    list.extend([
        CommandSpec::new("view.add_traces", "Add a traces view", IconName::AudioWaveform, add(TimeViewKind::Traces))
            .group("View")
            .hint("In Explore, next to the views open")
            .key("secondary-t")
            .enabled(needs_recording(s)),
        CommandSpec::new("view.add_heatmap", "Add a heatmap view", IconName::LayoutGrid, add(TimeViewKind::Heatmap))
            .group("View")
            .hint("In Explore, next to the views open")
            .key("secondary-h")
            .enabled(needs_recording(s)),
        CommandSpec::new("view.add_raster", "Add a raster view", IconName::ChartColumn, add(TimeViewKind::Raster))
            .group("View")
            .hint("Spikes by unit (needs a sorting's units)")
            .enabled(needs_recording(s)),
        CommandSpec::new("view.channels", "Channels", IconName::PanelLeft, dock(DockPlacement::Left))
            .group("View")
            .hint("Show or hide the channel list")
            .key("secondary-b")
            .enabled(needs_recording(s)),
        CommandSpec::new("view.inspector", "Inspector", IconName::PanelRight, dock(DockPlacement::Right))
            .group("View")
            .hint("Show or hide the inspector")
            .key("secondary-alt-b")
            .enabled(needs_recording(s)),
        CommandSpec::new("view.timeline", "Timeline", IconName::PanelBottom, dock(DockPlacement::Bottom))
            .group("View")
            .hint("Show or hide the timeline")
            .key("secondary-j")
            .enabled(needs_recording(s)),
        CommandSpec::new("view.dark_plots", "Dark plots in the light theme", IconName::Moon, move |_, cx| {
            let on = d1.read(cx).session.dark_plots;
            d1.update(cx, |s, cx| s.set_dark_plots(!on, cx));
        })
        .group("View")
        .hint("Traces, heatmaps and charts on a dark background, whatever the theme")
        .checked(move |cx| d2.read(cx).session.dark_plots),
        CommandSpec::new("view.follow_system", "Follow the system theme", IconName::SunMoon, move |window, cx| {
            let follow = f1.read(cx).session.dark.is_none();
            let choice = if follow { Some(f1.read(cx).is_dark()) } else { None };
            f1.update(cx, |s, cx| s.set_theme_choice(choice, cx));
            crate::app::DspApp::apply_theme(&f1, choice, window, cx);
        })
        .group("View")
        .hint("Dark or light as the system is set, while running")
        .checked(move |cx| f2.read(cx).session.dark.is_none()),
    ]);
    let ep = s.clone();
    list.push(
        CommandSpec::new("timeline.new_epoch", "New epoch from the visible window", IconName::Clock, move |_, cx| {
            crate::screens::explore::components::timeline_tab::new_epoch(&ep, cx)
        })
        .group("Timeline")
        .hint("Marks the span shown as an epoch")
        .enabled(needs_recording(s)),
    );
    // Process: every operation, a node on the Pipeline canvas
    for cat in catalog() {
        for it in cat.items {
            let (store, pipeline, template) = (s.clone(), c.pipeline.clone(), it.template.clone());
            list.push(
                CommandSpec::new(op_id(it.label), it.label, cat.icon, move |window, cx| {
                    store.update(cx, |s, cx| s.set_workspace(Workspace::Pipeline, cx));
                    let _ = pipeline.update(cx, |p, cx| p.add(&template, window, cx));
                })
                .group(cat.name)
                .hint(format!("{} · a node on the Pipeline canvas", it.hint)),
            );
        }
    }
    let (r1, rp) = (s.clone(), c.pipeline.clone());
    list.push(
        CommandSpec::with_args::<RecipeArgs>("process.recipe", "Add a recipe", IconName::Workflow, move |a, _, cx| {
            let recipe = dspk_session::recipe::builtin()
                .into_iter()
                .chain(r1.read(cx).doc.recipes.values().cloned())
                .find(|r| r.name == a.name)
                .ok_or_else(|| format!("no recipe {:?}", a.name))?;
            r1.update(cx, |s, cx| s.set_workspace(Workspace::Pipeline, cx));
            let _ = rp.update(cx, |p, cx| p.add_recipe(recipe, cx));
            Ok(Value::Null)
        })
        .group("Recipe")
        .hint("A recipe: a chain of operations as one node"),
    );
    let fc = c.clone();
    list.push(
        CommandSpec::new("process.find", "Find an operation…", IconName::Search, move |window, cx| {
            let filter: kitchen_shell::search::Filter = Rc::new(|c: &CommandSpec| c.id.starts_with("process.op."));
            fc.shell(cx, |sh, cx| sh.open_search_with(Some(("Find an operation".into(), filter)), window, cx));
        })
        .group("Process")
        .hint("Search the operations only")
        .key("secondary-shift-o")
        .read_only(),
    );
    // Help, where the app runs
    list.extend([
        CommandSpec::new("help.keys", "Keyboard & mouse", IconName::Keyboard, move |w, cx| help(w, cx))
            .group("Help")
            .hint("Every key and gesture")
            .key("f1")
            .read_only(),
        CommandSpec::new("help.about", "About dsp-kitchen", IconName::Info, move |w, cx| about(w, cx))
            .group("Help")
            .hint("Version, runtimes")
            .read_only(),
        CommandSpec::new("remote.this", "This computer", IconName::Monitor, |_, _| {})
            .group("App")
            .hint("dsp-kitchen runs on this computer")
            .checked(|_| true)
            .read_only(),
        CommandSpec::new("remote.connect", "Connect to a dsp-kitchen server…", IconName::Server, |_, _| {})
            .group("App")
            .hint("Run on a server")
            .enabled(|_| Err("Servers you added in Settings open recordings from File › Open from server".into())),
    ]);
    registry.extend(list);
    providers(registry, s);
}

/// The menu entries that follow what the session holds.
fn providers(registry: &Registry, s: &Entity<Store>) {
    let store = s.clone();
    registry.provide("file.recent", move |cx| {
        let recent = store.read(cx).session.recent.clone();
        if recent.is_empty() {
            return vec![];
        }
        let mut out = vec![MenuItem::Separator, MenuItem::label("Recent")];
        out.extend(recent.iter().take(8).map(|p| MenuItem::run(file_label(p), "file.open_path", json!({"path": p}))));
        out.push(MenuItem::command("file.clear_recent"));
        out
    });
    let store = s.clone();
    registry.provide("process.recipes", move |cx| {
        let recipes: Vec<String> = dspk_session::recipe::builtin()
            .into_iter()
            .chain(store.read(cx).doc.recipes.values().cloned())
            .map(|r| r.name)
            .collect();
        if recipes.is_empty() {
            return vec![];
        }
        vec![
            MenuItem::Separator,
            MenuItem::submenu_with_icon(
                "Recipes",
                IconName::Workflow,
                recipes
                    .into_iter()
                    .map(|n| MenuItem::run(n.clone(), "process.recipe", json!({"name": n})).icon(IconName::Workflow))
                    .collect(),
            ),
        ]
    });
    registry.provide("process.families", |_| {
        catalog()
            .into_iter()
            .map(|c| {
                MenuItem::submenu_with_icon(
                    c.name,
                    c.icon,
                    c.items.iter().map(|i| MenuItem::command(op_id(i.label))).collect(),
                )
            })
            .collect()
    });
}

/// The app menu (named after the app): recordings; Settings comes last (the frame's).
pub fn app_menu(cx: &App) -> Vec<MenuItem> {
    let mut items: Vec<MenuItem> = crate::ui::recording_picker::open_actions(cx)
        .iter()
        .map(|(_, pick)| MenuItem::command(if *pick == Pick::File { "file.open" } else { "file.open_folder" }))
        .collect();
    items.push(MenuItem::command("file.open_server"));
    #[cfg(not(target_family = "wasm"))]
    items.push(MenuItem::command("file.add_video"));
    // Real time: the devices (built with the `device` feature)
    #[cfg(feature = "device")]
    items.push(MenuItem::command("file.devices"));
    items.extend([
        MenuItem::command("file.synthetic"),
        MenuItem::command("file.tune"),
        MenuItem::provided("file.recent"),
        MenuItem::Separator,
        MenuItem::command("file.close_recording"),
        MenuItem::Separator,
        // Quit is the shell's (Ctrl+Q)
        MenuItem::command("shell.quit"),
    ]);
    items
}

/// The Process menu (Explore and the plugin workspaces): find an operation, a submenu per family,
/// the recipes.
fn process_menu() -> MenuSpec {
    MenuSpec::new(
        "Process",
        vec![
            MenuItem::command("process.find"),
            MenuItem::Separator,
            MenuItem::label("A node on the Pipeline canvas"),
            MenuItem::provided("process.families"),
            MenuItem::provided("process.recipes"),
        ],
    )
}

/// Explore's menu row: Edit, View, Timeline, Process.
pub fn explore_menus() -> Vec<MenuSpec> {
    let c = |id: &str| MenuItem::command(id.to_string());
    vec![
        MenuSpec::new("Edit", vec![c("edit.undo"), c("edit.redo")]),
        MenuSpec::new(
            "View",
            vec![
                c("view.add_traces"),
                c("view.add_heatmap"),
                c("view.add_raster"),
                MenuItem::Separator,
                c("view.channels"),
                c("view.inspector"),
                c("view.timeline"),
                MenuItem::Separator,
                c("view.dark_plots"),
                c("view.follow_system"),
                c("shell.theme"),
            ],
        ),
        MenuSpec::new("Timeline", vec![c("timeline.new_epoch")]),
        process_menu(),
    ]
}

/// The menu row of the workspaces plugins provide (Sorting) and Analysis: Edit, View, Process.
pub fn other_menus() -> Vec<MenuSpec> {
    let c = |id: &str| MenuItem::command(id.to_string());
    vec![
        MenuSpec::new("Edit", vec![c("edit.undo"), c("edit.redo")]),
        MenuSpec::new("View", vec![c("view.dark_plots"), c("view.follow_system"), c("shell.theme")]),
        process_menu(),
    ]
}

/// Spike sorting's menu row: Edit, View, Process, Export (Curate's Export to Phy… lives here instead of
/// cluttering the toolbar).
pub fn curation_menus() -> Vec<MenuSpec> {
    let c = |id: &str| MenuItem::command(id.to_string());
    vec![
        MenuSpec::new("Edit", vec![c("edit.undo"), c("edit.redo")]),
        MenuSpec::new("View", vec![c("view.dark_plots"), c("view.follow_system"), c("shell.theme")]),
        process_menu(),
        MenuSpec::new("Export", vec![c("curation.export_phy")]),
    ]
}

/// Opens `content` over the frame in a card ("Open from server").
pub fn modal(
    content: gpui_kit::AnyView,
    close: Rc<dyn Fn(&mut Window, &mut App)>,
    cx: &mut App,
) -> Entity<crate::app::Modal> {
    cx.new(|_| crate::app::Modal { content, close })
}
