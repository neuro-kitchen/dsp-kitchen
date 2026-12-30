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
use crate::screens::pipeline::KitchenPipeline;
use crate::screens::settings::{Section, SettingsScreen};
use crate::ui::recording_picker::{Pick, open_actions};
use crate::ui::theme::{self, color};
use crate::ui::widgets::EmptyState;

/// The synthetic recording of the start screen and the File menu.
pub const SYNTHETIC: (usize, f64, f64) = commands::SYNTHETIC;

mod code;
#[cfg(not(target_family = "wasm"))]
mod script_panels;
mod sheets;
#[cfg(test)]
mod tests;
mod workspace;

use code::ShellCell;
pub use sheets::{AboutSheet, HelpSheet, Modal, StatusReadings};
pub use workspace::WorkspaceBody;

pub struct DspApp {
    store: Entity<Store>,
    /// The frame: menus, search, status bar, Settings.
    pub shell: Entity<Shell>,
    /// Every command (menus, keys, search, agents).
    pub registry: Registry,
    pub explore: Entity<ExploreView>,
    pipeline: Entity<KitchenPipeline>,
    floating: Entity<crate::screens::floating::FloatingLayer>,
    /// The side panels written as scripts, while Settings has them on.
    #[cfg(not(target_family = "wasm"))]
    _script_panels: Entity<script_panels::ScriptPanels>,
    _subs: Vec<Subscription>,
}

/// Shows `view` over the frame, or hides it when it is the one shown (`toggle`).
fn overlay(shell: &ShellCell, view: Option<AnyView>, toggle: bool, window: &mut Window, cx: &mut App) {
    if let Some(s) = shell.get().and_then(|w| w.upgrade()) {
        s.update(cx, |s, cx| {
            let view = if toggle && s.has_overlay() { None } else { view };
            s.set_overlay(view, window, cx)
        });
    }
}

/// dsp-kitchen's sections of Settings.
fn settings_sections(store: &Entity<Store>, window: &mut Window, cx: &mut Context<DspApp>) -> Vec<SettingsSection> {
    let settings_view = cx.new(|cx| SettingsScreen::new(store.clone(), window, cx));
    Section::ALL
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
        .collect()
}

/// Binds every command's key (the time views bind their own), as `keybindings.toml` says in
/// `[commands]`; the file is written with every default when it is missing.
fn bind_keys(store: &Entity<Store>, registry: &Registry, cx: &mut App) {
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
        let pipeline = cx.new(|cx| KitchenPipeline::new(store.clone(), window, cx));
        let explore = cx.new(|cx| ExploreView::new(store.clone(), window, cx));
        let analytics = cx.new(|cx| crate::screens::analytics::AnalyticsWorkspace::new(store.clone(), window, cx));
        let floating = cx.new(|cx| crate::screens::floating::FloatingLayer::new(store.clone(), window, cx));

        // The commands, then the frame that draws them
        let registry = Registry::default();
        let shell_cell = ShellCell::default();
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
        commands::open_dropped(&store, window, cx);
        commands::register(&registry, &ctx);
        let open_browser = ctx.open_browser.clone();
        registry.extend(KitchenPipeline::commands(pipeline.downgrade()));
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
                _subs: vec![cx.subscribe(&store, |_, _, e: &AppEvent, cx| {
                    // Events the views themselves follow, or that change nothing drawn here
                    let elsewhere = matches!(
                        e,
                        AppEvent::WindowMoved
                            | AppEvent::PlaybackChanged
                            | AppEvent::PyramidProgress(_)
                            | AppEvent::ExportPhy
                            | AppEvent::OpenInCode(_)
                    );
                    if !elsewhere {
                        cx.notify();
                    }
                })],
            })
        };
        let workspaces: Vec<WorkspaceSpec> = Workspace::ALL
            .into_iter()
            .map(|w| {
                let menus = match w {
                    Workspace::Explore => commands::explore_menus(),
                    Workspace::Pipeline => KitchenPipeline::menu_specs(),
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
        let mut workspaces = workspaces;
        let code = code::code_workspace(&store, &pipeline, &registry, &shell_cell, window, cx);
        workspaces.push(WorkspaceSpec::code(code));
        let sections = settings_sections(&store, window, cx);
        let readings = cx.new(|cx| StatusReadings {
            store: store.clone(),
            _subs: vec![
                cx.subscribe(&store, |_, _, e: &AppEvent, cx| {
                    if matches!(e, AppEvent::Status | AppEvent::JobChanged | AppEvent::RecordingChanged) {
                        cx.notify();
                    }
                }),
                // What has no event of its own (the render time, the device, unread notifications)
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
        #[cfg(not(target_family = "wasm"))]
        {
            spec.layout = script_panels::layout_files(&store, cx);
        }
        let shell = cx.new(|cx| Shell::new(spec, window, cx));
        let _ = shell_cell.set(shell.downgrade());
        #[cfg(not(target_family = "wasm"))]
        let script_panels = cx.new(|cx| script_panels::ScriptPanels::new(&store, &shell, cx));

        bind_keys(&store, &registry, cx);
        crate::screens::versions::install(&store, cx);

        let subs = Self::subscriptions(&store, &shell, window, cx);
        let this = Self {
            store,
            shell,
            registry,
            explore,
            pipeline,
            floating,
            #[cfg(not(target_family = "wasm"))]
            _script_panels: script_panels,
            _subs: subs,
        };
        this.sync_shell(cx);
        this
    }

    /// The frame and the store follow each other: workspace, status line, recording, look.
    fn subscriptions(
        store: &Entity<Store>,
        shell: &Entity<Shell>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Vec<Subscription> {
        vec![
            cx.subscribe(shell, |this, _, e: &ShellEvent, cx| match e {
                ShellEvent::WorkspaceChanged(id) => {
                    // Scripts may have changed since (in Code, or in another editor)
                    if *id == commands::workspace_id(Workspace::Pipeline) {
                        this.pipeline.update(cx, |p, cx| p.rescan_scripts(cx));
                    }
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
            cx.subscribe(store, |this, _, e: &AppEvent, cx| {
                if matches!(
                    e,
                    AppEvent::RecordingChanged | AppEvent::WorkspaceChanged | AppEvent::Status | AppEvent::JobChanged
                ) {
                    this.sync_shell(cx);
                    cx.notify();
                }
            }),
            // settings.toml edited outside the app: its look
            cx.subscribe_in(store, window, |this, _, e: &AppEvent, window, cx| {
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
        ]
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

    /// Opens the recording at `path` in Explore.
    pub fn open_any(&mut self, path: PathBuf, cx: &mut Context<Self>) {
        self.store.update(cx, |s, cx| s.open(path, cx));
    }
}

impl Render for DspApp {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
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
