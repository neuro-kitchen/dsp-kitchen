//! The root view: kitchen-shell's frame (title bar with the DSP App menu, Help, the workspaces
//! (Explore · Sorting · Curation · Analysis, and Pipeline in the shared corner), the recording and where the app runs;
//! the workspace's menu row; the workspace as a card; the status bar with the jobs and this
//! computer's load; Settings; the search) around dsp-kitchen's workspaces, as lumen's. Every
//! action is a command of one registry (`crate::commands`), so the menus, the keys, the search and
//! an agent see the same list. Without a recording Explore shows the start screen.

use std::path::PathBuf;
use std::rc::Rc;

use gpui_kit::TestSupportExt as _;
use gpui_kit::assets::IconName;
use gpui_kit::component::button::{Button, ButtonVariants as _};
use gpui_kit::component::{ActiveTheme as _, Sizable as _, h_flex, v_flex};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::{
    AnyElement, AnyView, App, AppContext as _, Context, Entity, ExternalPaths, FontWeight, InteractiveElement as _,
    IntoElement, ParentElement as _, Render, SharedString, StatefulInteractiveElement as _, Styled as _, Subscription,
    WeakEntity, Window, div, px,
};
use kitchen_shell::{MenuItem, Registry, RemoteSpec, SettingsSection, Shell, ShellEvent, ShellSpec, WorkspaceSpec};

use crate::commands::{self, Ctx};
use crate::data::store::{AppEvent, Store, file_label};
use crate::navigation::actions::HELP;
use crate::navigation::route::Workspace;
use crate::screens::explore::ExploreView;
use crate::screens::settings::{Section, SettingsScreen};
use crate::ui::recording_picker::{Pick, open_actions};
use crate::ui::theme::{self, color};
use crate::ui::widgets::EmptyState;

/// The synthetic recording of the start screen and the File menu.
pub const SYNTHETIC: (usize, f64, f64) = commands::SYNTHETIC;

mod sheets;
#[cfg(test)]
mod tests;
mod workspace;

pub use sheets::{AboutSheet, HelpSheet, Modal, StatusReadings};
pub use workspace::WorkspaceBody;

pub struct DspApp {
    store: Entity<Store>,
    /// The frame: menus, search, status bar, Settings.
    pub shell: Entity<Shell>,
    /// Every command (menus, keys, search, agents).
    pub registry: Registry,
    pub explore: Entity<ExploreView>,
    pipeline: Entity<crate::screens::pipeline::kitchen_host::KitchenPipeline>,
    floating: Entity<crate::screens::floating::FloatingLayer>,
    _subs: Vec<Subscription>,
}

/// Shows `view` over the frame, or hides it when it is the one shown (`toggle`).
fn overlay(
    shell: &Rc<std::cell::OnceCell<WeakEntity<Shell>>>,
    view: Option<AnyView>,
    toggle: bool,
    window: &mut Window,
    cx: &mut App,
) {
    if let Some(s) = shell.get().and_then(|w| w.upgrade()) {
        s.update(cx, |s, cx| {
            let view = if toggle && s.has_overlay() { None } else { view };
            s.set_overlay(view, window, cx)
        });
    }
}

impl DspApp {
    pub fn new(store: Entity<Store>, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let choice = store.read(cx).session.dark;
        Self::apply_theme(&store, choice, window, cx);
        store.update(cx, |s, cx| s.suggest_tuning_once(cx));
        // Name the compute device once, off the UI thread (wgpu lists its adapters)
        let found = store.clone();
        cx.spawn(async move |_, cx| {
            let device = cx.background_spawn(async { crate::data::device::DeviceInfo::discover() }).await;
            let _ = found.update(cx, |s, cx| s.set_device(device, cx));
        })
        .detach();
        let pipeline =
            cx.new(|cx| crate::screens::pipeline::kitchen_host::KitchenPipeline::new(store.clone(), window, cx));
        let explore = cx.new(|cx| ExploreView::new(store.clone(), window, cx));
        let analytics = cx.new(|cx| crate::screens::analytics::AnalyticsWorkspace::new(store.clone(), window, cx));
        let floating = cx.new(|cx| crate::screens::floating::FloatingLayer::new(store.clone(), window, cx));

        // The commands, then the frame that draws them
        let registry = Registry::default();
        let shell_cell: Rc<std::cell::OnceCell<WeakEntity<Shell>>> = Rc::default();
        let close: Rc<dyn Fn(&mut Window, &mut App)> = {
            let cell = shell_cell.clone();
            Rc::new(move |w, cx| overlay(&cell, None, false, w, cx))
        };
        let help = cx.new(|cx| HelpSheet::new(close.clone(), window, cx));
        let about = cx.new(|_| AboutSheet { close: close.clone() });
        let (c1, c2, c3) = (shell_cell.clone(), shell_cell.clone(), shell_cell.clone());
        let browser_store = store.clone();
        let ctx = Ctx {
            store: store.clone(),
            shell: shell_cell.clone(),
            explore: explore.downgrade(),
            pipeline: pipeline.downgrade(),
            toggle_help: Rc::new(move |w, cx| overlay(&c1, Some(help.clone().into()), true, w, cx)),
            toggle_about: Rc::new(move |w, cx| overlay(&c2, Some(about.clone().into()), true, w, cx)),
            open_devices: {
                let (close, cell, store) = (close.clone(), shell_cell.clone(), store.clone());
                Rc::new(move |w, cx| {
                    #[cfg(feature = "device")]
                    {
                        let panel = cx.new(|cx| crate::screens::devices::DevicesPanel::new(store.clone(), cx));
                        let modal = commands::modal(panel.into(), close.clone(), cx);
                        overlay(&cell, Some(modal.into()), false, w, cx);
                    }
                    #[cfg(not(feature = "device"))]
                    let _ = (&close, &cell, &store, w, cx);
                })
            },
            open_browser: {
                Rc::new(move |w, cx| {
                    let picker =
                        cx.new(|cx| crate::screens::server_picker::ServerPicker::new(browser_store.clone(), w, cx));
                    let (cell, store, handle) = (c3.clone(), browser_store.clone(), w.window_handle());
                    cx.subscribe(&picker, move |_, e: &crate::screens::server_picker::PickerEvent, cx| {
                        // A sorting opens in Curation (its plugin goes there)
                        if matches!(e, crate::screens::server_picker::PickerEvent::Recording) {
                            store.update(cx, |s, cx| s.set_workspace(Workspace::Explore, cx));
                        }
                        let cell = cell.clone();
                        let _ = handle.update(cx, move |_, window, cx| overlay(&cell, None, false, window, cx));
                    })
                    .detach();
                    overlay(&c3, Some(picker.into()), false, w, cx);
                })
            },
        };
        // A page on its own: what is dropped on the window opens (no dialog, no browser prompt)
        #[cfg(target_family = "wasm")]
        commands::open_dropped(&store, ctx.open_browser.clone(), window, cx);
        commands::register(&registry, &ctx);
        let open_browser = ctx.open_browser.clone();
        registry.extend(crate::screens::pipeline::kitchen_host::KitchenPipeline::commands(pipeline.downgrade()));
        let workspace = pipeline.read(cx).workspace().clone();
        kitchen_pipeline::PipelineWorkspace::register(workspace.downgrade(), &registry);

        let body = |w: Workspace, cx: &mut Context<Self>| {
            let (store, explore, pipeline, analytics, open_browser) =
                (store.clone(), explore.clone(), pipeline.clone(), analytics.clone(), open_browser.clone());
            cx.new(|cx| WorkspaceBody {
                store: store.clone(),
                workspace: w,
                explore,
                pipeline,
                analytics,
                plugin_view: None,
                open_browser,
                _subs: vec![cx.subscribe(&store, |_, _, _: &AppEvent, cx| cx.notify())],
            })
        };
        let workspaces: Vec<WorkspaceSpec> = Workspace::ALL
            .into_iter()
            .map(|w| {
                let menus = match w {
                    Workspace::Explore => commands::explore_menus(),
                    Workspace::Pipeline => crate::screens::pipeline::kitchen_host::KitchenPipeline::menu_specs(),
                    Workspace::Sorting => commands::curation_menus(),
                    _ => commands::other_menus(),
                };
                // Pipeline sits in the shared corner at the right (Ctrl/⌘+Alt+P), the views in the switcher
                let spec = if w == Workspace::Pipeline {
                    WorkspaceSpec::pipeline(body(w, cx))
                } else {
                    WorkspaceSpec::new(commands::workspace_id(w), w.title(), w.icon(), body(w, cx))
                };
                let spec = spec.hint(w.hint()).menus(menus);
                // A plugin's controls in the menu row (Spike sorting: the run, Sort | Curate)
                let bar = crate::plugin::plugins()
                    .iter()
                    .filter(|p| p.provides(w))
                    .find_map(|p| p.menu_bar(w, &store, window, cx));
                match bar {
                    Some(bar) => spec.bar(bar),
                    None => spec,
                }
            })
            .collect();
        // kitchen's Code workspace at the right, beside Pipeline (Ctrl/⌘+Alt+C): the user's scripts,
        // dsp-kitchen's port types, and the open recording as the script's context. On a computer
        // the scripts are files; on a page they are kept in the browser's storage and run on a
        // computer or a server. A script marked `@dspk.op` is a pipeline step: "Add to pipeline"
        // puts it on the canvas with its parameters' defaults.
        let workspaces = {
            let mut workspaces = workspaces;
            kitchen_editor::keys::bind_keys(cx);
            #[cfg(not(target_family = "wasm"))]
            let (dir, store_): (PathBuf, Rc<dyn kitchen_editor::ScriptStore>) = (
                crate::data::preferences::Session::scripts_dir()
                    .unwrap_or_else(|| std::env::temp_dir().join("dspk-scripts")),
                Rc::new(kitchen_editor::FileStore),
            );
            #[cfg(target_family = "wasm")]
            let (dir, store_): (PathBuf, Rc<dyn kitchen_editor::ScriptStore>) = (
                PathBuf::from(crate::platform::SCRIPTS_DIR),
                Rc::new(
                    kitchen_editor::MemoryStore::new(crate::platform::kept_scripts())
                        .on_save(|p, t| crate::platform::keep_script(p, t)),
                ),
            );
            let types = ["signal", "events", "table", "sorting"].map(String::from).to_vec();
            let st = store.clone();
            let code = cx.new(|cx| {
                #[allow(unused_mut)]
                let mut ws = kitchen_editor::CodeWorkspace::with_store(
                    dir,
                    store_,
                    Some(dspk_pipeline::script_info::options()),
                    types,
                    move |cx| {
                        let s = st.read(cx);
                        let rec = s.recording.as_ref();
                        serde_json::json!({
                            "recording": rec.and_then(|r| r.path.as_ref()).map(|p| p.display().to_string()),
                            "name": rec.map(|r| r.name.clone()),
                        })
                    },
                    window,
                    cx,
                );
                // A page: a script runs on the server that served it (its `scripts` plugin, a page
                // paired with control); a page on its own runs none
                #[cfg(target_family = "wasm")]
                ws.set_async_runner(Rc::new(|script, text, input| {
                    let name = script.path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
                    Box::pin(async move {
                        if !crate::platform::remote::served() {
                            return Err("Scripts run in the desktop app or on a server: open this page from \
                                        `dspk serve` to run them; here they are written and kept"
                                .to_string());
                        }
                        let body = serde_json::to_vec(&serde_json::json!({"name": name, "text": text, "input": input}))
                            .map_err(|e| e.to_string())?;
                        let reply = crate::platform::remote::plugin_call("scripts", "run", body)
                            .await
                            .map_err(|e| format!("{e:#}"))?;
                        let v: serde_json::Value = serde_json::from_slice(&reply).map_err(|e| e.to_string())?;
                        let text = |k: &str| v[k].as_str().unwrap_or_default().to_string();
                        Ok(kitchen_editor::RunOutput {
                            ok: v["ok"].as_bool().unwrap_or(false),
                            stdout: text("stdout"),
                            stderr: text("stderr"),
                            result: v.get("result").filter(|r| !r.is_null()).cloned(),
                            errors: v["errors"]
                                .as_array()
                                .map(|a| {
                                    a.iter()
                                        .filter_map(|e| {
                                            Some((e["line"].as_u64()? as usize, e["message"].as_str()?.to_string()))
                                        })
                                        .collect()
                                })
                                .unwrap_or_default(),
                        })
                    })
                }));
                ws
            });
            let (st, pl) = (store.clone(), pipeline.clone());
            cx.subscribe_in(&code, window, move |_, code, e: &kitchen_editor::CodeEvent, window, cx| {
                if let kitchen_editor::CodeEvent::AddToPipeline(spec) = e {
                    let text = code.read(cx).editor().map(|ed| ed.read(cx).text(cx)).unwrap_or_default();
                    match dspk_pipeline::script_info::describe(&spec.script, &text) {
                        Some(info) if info.usable() => {
                            let template = crate::screens::pipeline::catalog::Template::Op(info.node());
                            st.update(cx, |s, cx| s.set_workspace(Workspace::Pipeline, cx));
                            pl.update(cx, |p, cx| p.add(&template, window, cx));
                        }
                        Some(info) => st.update(cx, |s, cx| {
                            s.set_status(
                                format!("{} is not a pipeline step: {}", info.title, info.problems.join("; ")),
                                cx,
                            )
                        }),
                        None => st.update(cx, |s, cx| {
                            s.set_status("Not a pipeline step: mark the function with @dspk.op".to_string(), cx)
                        }),
                    }
                }
            })
            .detach();
            // "Open in Code" (a script node in the Pipeline): the script opened, Code shown
            {
                #[derive(serde::Deserialize, schemars::JsonSchema)]
                struct OpenScript {
                    /// The script's file.
                    path: PathBuf,
                }
                let (code, shell) = (code.clone(), shell_cell.clone());
                registry.add(
                    kitchen_shell::CommandSpec::with_args::<OpenScript>(
                        "code.open",
                        "Open a script in Code",
                        IconName::FileCode,
                        move |a, window, cx| {
                            if !code.update(cx, |c, cx| c.open_path(&a.path, window, cx)) {
                                return Err(format!("{}: not in the scripts folder", a.path.display()));
                            }
                            if let Some(shell) = shell.get().and_then(|s| s.upgrade()) {
                                shell.update(cx, |s, cx| s.set_workspace("code", cx));
                            }
                            Ok(serde_json::Value::Null)
                        },
                    )
                    .group("Code")
                    .hint("Opens the script in the Code workspace"),
                );
            }
            // The pipeline as JSON, view only, as it is now: a block added shows at once
            {
                let show = |store: &Entity<Store>, code: &Entity<kitchen_editor::CodeWorkspace>, cx: &mut App| {
                    let text = crate::screens::pipeline::kitchen_host::pipeline_json(&store.read(cx).doc.graph);
                    code.update(cx, |c, cx| c.set_document("pipeline.json", text, cx));
                    // What the plugins keep (a sorter run's parameters…), registered by each
                    for p in crate::plugin::plugins() {
                        if let Some((prefix, docs)) = p.code_documents(store, cx) {
                            code.update(cx, |c, cx| c.set_documents(prefix, docs, cx));
                        }
                    }
                };
                show(&store, &code, cx);
                let code = code.downgrade();
                let shell = shell_cell.clone();
                cx.subscribe(&store, move |_, store, e: &AppEvent, cx| {
                    let Some(code) = code.upgrade() else { return };
                    match e {
                        AppEvent::Document(_) | AppEvent::RecordingChanged => show(&store, &code, cx),
                        // A plugin's document (a run's record): made current, opened, Code shown
                        AppEvent::OpenInCode(name) => {
                            show(&store, &code, cx);
                            if code.update(cx, |c, cx| c.open_document(name, cx))
                                && let Some(shell) = shell.get().and_then(|s| s.upgrade())
                            {
                                shell.update(cx, |s, cx| s.set_workspace("code", cx));
                            }
                        }
                        _ => {}
                    }
                })
                .detach();
            }
            // The Console under the editor: the plugins' tables by name (`units`, `channels`), their
            // columns written in the project's `.dspk/variables/` when code uses them. Desktop
            // only (a cell runs a process)
            #[cfg(not(target_family = "wasm"))]
            {
                let project =
                    |s: &Store| s.active_view().map(|v| v.recording.path.clone()).filter(|p| p.is_file() || p.is_dir());
                let fallback = crate::data::preferences::Session::scripts_dir()
                    .and_then(|d| d.parent().map(std::path::Path::to_path_buf))
                    .unwrap_or_else(std::env::temp_dir);
                let (st_dir, st_tables, st_open, st_sent) =
                    (store.clone(), store.clone(), store.clone(), store.clone());
                let fb = fallback.clone();
                let host = Rc::new(kitchen_editor::TablesHost {
                    dir: Rc::new(move |cx| match project(st_dir.read(cx)) {
                        Some(rec) => kitchen_shell::project::ProjectLayout::of_data(&rec, "dspk").variables_dir(),
                        None => fb.join("variables"),
                    }),
                    tables: Rc::new(move |cx| {
                        crate::plugin::plugins().iter().flat_map(|p| p.console_tables(&st_tables, cx)).collect()
                    }),
                    open: Rc::new(move |name, cx| {
                        let name = name.to_string();
                        st_open.update(cx, |s, cx| s.set_status(format!("{name}: shown in Sort and Curate"), cx));
                    }),
                    sent: Rc::new(move |tables, cx| {
                        let names: Vec<String> = tables.iter().map(|t| t.name.clone()).collect();
                        st_sent.update(cx, |s, cx| {
                            s.set_status(
                                format!("Code handed over {} (kept in the Console's folder)", names.join(", ")),
                                cx,
                            )
                        });
                    }),
                });
                let folder = project(store.read(cx))
                    .and_then(|r| r.parent().map(std::path::Path::to_path_buf))
                    .unwrap_or(fallback.clone());
                let console_dir = fallback.join("console");
                let console = cx.new(|cx| kitchen_editor::ConsoleView::new(host, folder, console_dir, window, cx));
                code.update(cx, |c, _| c.set_console(console));
            }
            workspaces.push(WorkspaceSpec::code(code));
            workspaces
        };
        let settings_view = cx.new(|cx| SettingsScreen::new(store.clone(), window, cx));
        let sections: Vec<SettingsSection> = Section::ALL
            .into_iter()
            .map(|sec| {
                let view = settings_view.clone();
                let s = SettingsSection::new(sec.title(), sec.icon(), move |window, cx| {
                    view.update(cx, |v, cx| v.body(sec, window, cx))
                });
                match sec.group() {
                    Some(g) => s.group(g),
                    None => s,
                }
            })
            .collect();
        // uv, ruff and ty (kitchen's section; loading it sets the choices for the process). A
        // browser runs no programs.
        // (uv, ruff and ty's choices are in Programs › Language servers, with their health)
        let readings = cx.new(|cx| StatusReadings {
            store: store.clone(),
            _subs: vec![
                cx.subscribe(&store, |_, _, _: &AppEvent, cx| cx.notify()),
                cx.observe(&store, |_, _, cx| cx.notify()),
            ],
        });
        let mut spec = ShellSpec::new("dsp-kitchen", registry.clone(), workspaces);
        spec.app_menu = commands::app_menu(cx);
        spec.help_menu = vec![MenuItem::command("help.about"), MenuItem::Separator, MenuItem::command("help.keys")];
        spec.help_links = vec![
            kitchen_shell::HelpLink::docs("dsp-kitchen", "https://neuro-kitchen.github.io/dsp-kitchen/"),
            kitchen_shell::HelpLink::issues("https://github.com/neuro-kitchen/dsp-kitchen/issues"),
        ];
        spec.settings = sections;
        // What the plugins install beside the app (sorter programs…), registered by each
        spec.programs = crate::plugin::plugins().iter().flat_map(|p| p.programs()).collect();
        // ty, ruff, rust-analyzer: found, their health, Install (kitchen's page; it loads the
        // Python tools' choices and sets them for the process)
        #[cfg(not(target_family = "wasm"))]
        if let Some(file) = crate::data::preferences::Session::python_tools_path() {
            spec.programs.push(kitchen_editor::language_servers_page::page(file));
        }
        spec.remote = Some(RemoteSpec {
            label: crate::platform::host_label().into(),
            icon: IconName::Server,
            menu: vec![MenuItem::command("remote.this"), MenuItem::Separator, MenuItem::command("remote.connect")],
        });
        spec.status_items = Some(Rc::new(move |_, _| readings.clone().into_any_element()));
        // Who works: a person's name (or a guest) on what is done and saved
        spec.people = true;
        let shell = cx.new(|cx| Shell::new(spec, window, cx));
        let _ = shell_cell.set(shell.downgrade());

        // Keys: every command's (the time views bind their own), as `keybindings.toml` says in
        // `[commands]`; the file is written with every default when it is missing
        let commands = registry.all();
        let defaults: Vec<(String, Vec<String>)> =
            commands.iter().map(|c| (c.id.to_string(), c.key.iter().map(|k| k.to_string()).collect())).collect();
        let borrowed: Vec<(&str, Vec<&str>)> =
            defaults.iter().map(|(id, keys)| (id.as_str(), keys.iter().map(String::as_str).collect())).collect();
        let slices: Vec<(&str, &[&str])> = borrowed.iter().map(|(id, keys)| (*id, keys.as_slice())).collect();
        let probe =
            |key: &str| gpui_kit::KeyBinding::load(key, Box::new(gpui_kit::NoAction), None, false, None, cx).is_ok();
        for ((id, keys), mut command) in
            crate::data::settings::resolve("commands", &slices, probe).into_iter().zip(commands)
        {
            // A command has one key: the first the file gives it
            let key = keys.first().map(|k| gpui_kit::SharedString::from(k.clone()));
            if command.id.as_ref() == id && command.key != key {
                command.key = key;
                registry.add(command);
            }
        }
        for bad in registry.bind_keys(None, cx) {
            eprintln!("key binding: {bad}");
        }
        if store.read(cx).has_settings_file()
            && let Some(path) = crate::data::preferences::Session::keybindings_path()
            && let Err(e) = crate::data::settings::write_default_keybindings(&path)
        {
            tracing::warn!("could not write {}: {e}", path.display());
        }
        let notices = crate::data::settings::take_notices();
        for notice in &notices {
            eprintln!("{notice}");
        }
        if let Some(first) = notices.into_iter().next() {
            store.update(cx, |s, cx| s.set_status(first, cx));
        }

        // The frame and the store follow each other: workspace, status line, recording, look
        let subs = vec![
            cx.subscribe(&shell, |this, _, e: &ShellEvent, cx| match e {
                ShellEvent::WorkspaceChanged(id) => {
                    if let Some(w) = Workspace::ALL.into_iter().find(|w| commands::workspace_id(*w) == *id) {
                        this.store.update(cx, |s, cx| s.set_workspace(w, cx));
                    }
                }
                ShellEvent::LookChanged(look) => {
                    let look = *look;
                    this.store.update(cx, |s, cx| {
                        s.set_theme_choice(Some(look.dark), cx);
                        s.set_accent(look.accent, cx);
                        s.set_dark(look.dark, cx);
                    });
                }
            }),
            cx.subscribe(&store, |this, _, e: &AppEvent, cx| {
                if matches!(
                    e,
                    AppEvent::RecordingChanged | AppEvent::WorkspaceChanged | AppEvent::Status | AppEvent::JobChanged
                ) {
                    this.sync_shell(cx);
                    cx.notify();
                }
            }),
            // settings.toml edited outside the app: its look
            cx.subscribe_in(&store, window, |this, _, e: &AppEvent, window, cx| {
                if matches!(e, AppEvent::SettingsChanged) {
                    let choice = this.store.read(cx).session.dark;
                    Self::apply_theme(&this.store, choice, window, cx);
                }
            }),
            // Follow the system's light / dark until the user picks one
            cx.observe_window_appearance(window, |this, window, cx| {
                if this.store.read(cx).session.dark.is_none() {
                    Self::apply_theme(&this.store, None, window, cx);
                }
            }),
        ];
        let this = Self { store, shell, registry, explore, pipeline, floating, _subs: subs };
        this.sync_shell(cx);
        this
    }

    /// Tells the frame what changed in the store: the workspace, the status line, the recording.
    fn sync_shell(&self, cx: &mut App) {
        let s = self.store.read(cx);
        let workspace = commands::workspace_id(s.workspace);
        let status = s.status.clone();
        // The file, then the source the active view reads (what is drawn and edited)
        let project: Option<SharedString> = s.recording.as_ref().map(|r| {
            let source =
                s.active_view().map(|v| s.view_source(v)).unwrap_or_else(|| r.sources.default_entry().id.clone());
            let several = r.sources.entries().len() > 1;
            let name =
                if several { format!("{} · {}", r.name, r.sources.entry(&source).name) } else { r.name.clone() };
            format!("{name} · {}", r.summary_of(&source)).into()
        });
        self.shell.update(cx, |sh, cx| {
            if sh.workspace_id() != workspace {
                sh.set_workspace(&workspace, cx);
            }
            if sh.status().as_ref() != status.as_str() {
                sh.set_status(status, cx);
            }
            sh.set_project(Some(project.unwrap_or_else(|| "No recording".into())), cx);
        });
    }

    /// Light, dark, or the system's (`None`), with the user's accent (kitchen-ui's look: shared
    /// grey neutrals, lime unless the user picked another accent); the store learns which, for
    /// the plot colours.
    pub(crate) fn apply_theme(store: &Entity<Store>, dark: Option<bool>, window: &mut Window, cx: &mut App) {
        let accent = store.read(cx).session.accent;
        theme::configure(dark, accent, window);
        theme::apply(window, cx);
        let is_dark = dark.unwrap_or_else(|| theme::system_dark(window));
        store.update(cx, |s, cx| s.set_dark(is_dark, cx));
    }

    /// Opens the recording at `path` in Explore. (Sorting folders open in Curation, parked in
    /// `.refactoring/dspk-app/`.)
    pub fn open_any(&mut self, path: PathBuf, cx: &mut Context<Self>) {
        self.store.update(cx, |s, cx| s.open(path, cx));
    }
}

impl Render for DspApp {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let _ = &self.pipeline;
        let (notifs_open, notifs) = {
            let s = self.store.read(cx);
            (s.notifications_open, s.notifications.clone())
        };
        let notif_popover =
            notifs_open.then(|| {
                let t = cx.theme();
                let (bg, muted, item_bg) = (t.popover, t.muted_foreground, t.secondary);
                let s_clear = self.store.clone();
                let s_close = self.store.clone();
                v_flex()
                    .id("notifications-popover")
                    .absolute()
                    .bottom(px(34.))
                    .right(px(10.))
                    .w(px(360.))
                    .max_h(px(320.))
                    .p_3()
                    .gap_2()
                    .rounded_lg()
                    .bg(bg)
                    .shadow_lg()
                    .on_click(|_, _, cx| cx.stop_propagation())
                    .child(
                        h_flex()
                            .items_center()
                            .child(div().text_xs().font_weight(FontWeight::SEMIBOLD).child("Notifications"))
                            .child(div().flex_1())
                            .when(!notifs.is_empty(), |d| {
                                d.child(
                                    Button::new("notifs-clear").ghost().xsmall().label("Clear").on_click(
                                        move |_, _, cx| s_clear.update(cx, |s, cx| s.clear_notifications(cx)),
                                    ),
                                )
                            })
                            .child(
                                crate::ui::widgets::icon_button("notifs-close", IconName::Close, "Close")
                                    .xsmall()
                                    .on_click(move |_, _, cx| s_close.update(cx, |s, cx| s.toggle_notifications(cx))),
                            ),
                    )
                    .child(
                        v_flex()
                            .id("notifications-list")
                            .flex_1()
                            .min_h_0()
                            .gap_1()
                            .overflow_y_scroll()
                            .when(notifs.is_empty(), |d| {
                                d.child(div().py_2().text_xs().text_color(muted).child("No notifications yet."))
                            })
                            .children(notifs.into_iter().enumerate().map(|(i, msg)| {
                                div().id(("notif-item", i)).px_2().py_1().rounded_md().bg(item_bg).text_xs().child(msg)
                            })),
                    )
            });
        div()
            .id("dspk-app")
            .size_full()
            .relative()
            // A file or folder dropped anywhere opens it
            .on_drop(cx.listener(|this, paths: &ExternalPaths, _, cx| {
                if let Some(p) = paths.paths().first().cloned() {
                    this.open_any(p, cx);
                }
            }))
            .child(self.shell.clone())
            .child(self.floating.clone())
            .children(notif_popover)
    }
}
