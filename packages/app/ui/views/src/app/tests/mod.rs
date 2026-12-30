mod extended;
mod project;
mod store;
use extended::wait_long;

use std::time::Duration;

use gpui_kit::base::dock::DockPlacement;
use gpui_kit::test::TestWindowExt as _;
use gpui_kit::{
    AnyWindowHandle, AppContext as _, Bounds, Entity, Point, TestAppContext, WindowBounds, WindowOptions, px, size,
};

use super::DspApp;
use crate::data::preferences::Session;
use crate::data::recording::{Dataset, SourceSet};
use crate::data::store::{Recording, Store};
use crate::navigation::route::Workspace;
use crate::screens::explore::trace::renderer::TimeViewKind;
use crate::screens::explore::{ExploreVm, TraceVm};

fn open(cx: &mut TestAppContext) -> (AnyWindowHandle, Entity<Store>, Entity<DspApp>) {
    open_at(cx, 1400., 900.)
}

/// The app in a `width` × `height` window.
fn open_at(cx: &mut TestAppContext, width: f32, height: f32) -> (AnyWindowHandle, Entity<Store>, Entity<DspApp>) {
    // Frames come back from real render threads: allow their wake-ups from the start
    cx.executor().allow_parking();
    let (opening, store) = cx.update(|cx| {
        gpui_kit::init(cx);
        crate::navigation::actions::bind_keys(cx);
        crate::data::services::Services::install(cx);
        let store = cx.new(|_| Store::new(Session::new(), None));
        let bounds = Bounds { origin: Point::default(), size: size(px(width), px(height)) };
        let options = WindowOptions { window_bounds: Some(WindowBounds::Windowed(bounds)), ..Default::default() };
        let s = store.clone();
        (gpui_kit::open_window(options, cx, move |window, cx| cx.new(|cx| DspApp::new(s, window, cx))), store)
    });
    cx.run_until_parked();
    let (window, app) = kitchen_ui::window::ready(opening).expect("open test window");
    (window, store, app)
}

/// A test's own folder under `target/dspk-app-views-tests/`, emptied first: the app keeps a
/// session beside each recording it opens (`.dspk/session.json`), so a
/// shared or reused folder hands one run's (or test's) graph to the next.
fn test_dir(name: &str) -> std::path::PathBuf {
    let dir = std::path::PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../../../../target/dspk-app-views-tests"))
        .join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Waits (real time) for work on the render threads to come back to the UI.
fn wait_until(cx: &mut TestAppContext, window: AnyWindowHandle, mut done: impl FnMut(&mut TestAppContext) -> bool) {
    cx.executor().allow_parking();
    for _ in 0..500 {
        cx.update_window(window, |_, window, cx| window.render_frame(cx)).unwrap();
        cx.run_until_parked();
        if done(cx) {
            return;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    panic!("timed out");
}

fn explore(cx: &mut TestAppContext, app: &Entity<DspApp>) -> Entity<ExploreVm> {
    cx.update(|cx| app.read(cx).explore.read(cx).vm.clone())
}

fn views(cx: &mut TestAppContext, app: &Entity<DspApp>) -> Vec<Entity<TraceVm>> {
    let ex = explore(cx, app);
    cx.update(|cx| ex.read(cx).views.clone())
}

/// Installs a synthetic 16-channel, 10 s recording.
fn install(cx: &mut TestAppContext, store: &Entity<Store>) {
    cx.update(|cx| {
        let ds = Dataset::generate_synthetic(16, 10_000.0, 10.0);
        store.update(cx, |s, cx| s.install(Recording::new(SourceSet::single(ds), None), cx));
    });
    cx.run_until_parked();
}

/// Every view shows a frame drawn for the current window.
fn all_drawn_for_window(cx: &mut TestAppContext, store: &Entity<Store>, app: &Entity<DspApp>) -> bool {
    let vs = views(cx, app);
    cx.update(|cx| {
        let start = store.read(cx).timeline.window_start_sec;
        vs.iter().all(|v| v.read(cx).shown.as_ref().is_some_and(|s| (s.start - start).abs() < 1e-9))
    })
}

/// Closes whatever a command opened (Settings, the search, an overlay), so the next starts
/// from the plain app.
fn reset(cx: &mut TestAppContext, window: AnyWindowHandle, app: &Entity<DspApp>) {
    let shell = cx.update(|cx| app.read(cx).shell.clone());
    cx.update_window(window, |_, window, cx| {
        shell.update(cx, |s, cx| {
            s.show_settings(None, window, cx);
            s.set_overlay(None, window, cx);
            if s.search().is_some() {
                s.open_search(window, cx);
            }
        })
    })
    .unwrap();
}

/// Every command runs and the app still draws after each (those opening a system file dialog,
/// quitting, benchmarking the GPU or writing files aside; those that cannot run now say why,
/// those needing arguments say which).
#[gpui_kit::test]
fn every_command_runs(cx: &mut TestAppContext) {
    let (window, store, app) = open(cx);
    install(cx, &store);
    let registry = cx.update(|cx| app.read(cx).registry.clone());
    let commands = registry.all();
    assert!(commands.len() > 60, "every action is a command: {}", commands.len());
    let skip = [
        "file.open",
        "file.open_folder",
        "file.open_server",
        "file.tune",
        "file.close_recording",
        "file.clear_recent",
        "pipeline.add_recording_file",
        "pipeline.write",
        "process.op.recording_from_file",
    ];
    for c in commands.into_iter().filter(|c| !skip.contains(&c.id.as_ref())) {
        let r =
            cx.update_window(window, |_, window, cx| registry.run(&c.id, serde_json::Value::Null, window, cx)).unwrap();
        if let Err(e) = r {
            assert!(!e.is_empty(), "{} says why it did not run", c.id);
        }
        cx.run_until_parked();
        cx.update_window(window, |_, window, cx| window.render_frame(cx)).unwrap();
        reset(cx, window, &app);
    }
}

/// Every menu of every workspace names registered commands, its providers' entries too.
#[gpui_kit::test]
fn every_menu_entry_is_a_command(cx: &mut TestAppContext) {
    use kitchen_shell::MenuItem;
    let (_window, store, app) = open(cx);
    install(cx, &store);
    let registry = cx.update(|cx| app.read(cx).registry.clone());
    fn walk(items: &[MenuItem], registry: &kitchen_shell::Registry, cx: &gpui_kit::App, out: &mut Vec<String>) {
        for i in items {
            match i {
                MenuItem::Command(id) | MenuItem::Run { command: id, .. } => out.push(id.to_string()),
                MenuItem::Submenu { items, .. } => walk(items, registry, cx, out),
                MenuItem::Provided(p) => walk(&registry.provided(p, cx), registry, cx, out),
                _ => {}
            }
        }
    }
    let mut menus = crate::commands::explore_menus();
    menus.extend(crate::commands::other_menus());
    menus.extend(crate::screens::pipeline::kitchen_host::KitchenPipeline::menu_specs());
    let mut ids = Vec::new();
    cx.update(|cx| {
        for m in &menus {
            walk(&m.items, &registry, cx, &mut ids);
        }
        walk(&crate::commands::app_menu(cx), &registry, cx, &mut ids);
    });
    assert!(ids.len() > 60, "the menus hold the commands: {}", ids.len());
    for id in ids {
        assert!(registry.get(&id).is_some(), "{id} is registered");
    }
}

/// Settings chosen in the search opens (the command runs once the search has closed), with
/// dsp-kitchen's sections after the frame's Appearance.
#[gpui_kit::test]
fn settings_opens_from_the_search(cx: &mut TestAppContext) {
    let (window, _store, app) = open(cx);
    let shell = cx.update(|cx| app.read(cx).shell.clone());
    cx.update_window(window, |_, window, cx| shell.update(cx, |s, cx| s.open_search(window, cx))).unwrap();
    let search = cx.update(|cx| shell.read(cx).search().expect("the search is open"));
    cx.update(|cx| search.update(cx, |_, cx| cx.emit(kitchen_shell::SearchEvent::Run("shell.settings".into()))));
    cx.run_until_parked();
    cx.update_window(window, |_, window, cx| window.render_frame(cx)).unwrap();
    cx.run_until_parked();
    cx.update(|cx| {
        assert!(shell.read(cx).search().is_none(), "the search closed");
        assert_eq!(shell.read(cx).settings_section(), Some(0), "Settings opened");
    });
    for (i, sec) in crate::screens::settings::Section::ALL.iter().enumerate() {
        assert_eq!(cx.update(|cx| shell.read(cx).settings_index(sec.title())), Some(i + 1));
        cx.update_window(window, |_, window, cx| shell.update(cx, |s, cx| s.show_settings(Some(i + 1), window, cx)))
            .unwrap();
        cx.update_window(window, |_, window, cx| window.render_frame(cx)).unwrap();
    }
}

/// The workspace follows the store and the frame alike.
#[gpui_kit::test]
fn the_frame_and_the_store_share_the_workspace(cx: &mut TestAppContext) {
    let (window, store, app) = open(cx);
    let shell = cx.update(|cx| app.read(cx).shell.clone());
    cx.update(|cx| store.update(cx, |s, cx| s.set_workspace(Workspace::Analysis, cx)));
    cx.run_until_parked();
    cx.update_window(window, |_, window, cx| window.render_frame(cx)).unwrap();
    assert_eq!(cx.update(|cx| shell.read(cx).workspace_id()).as_ref(), "analysis");
    cx.update(|cx| shell.update(cx, |s, cx| s.set_workspace("pipeline", cx)));
    cx.run_until_parked();
    assert_eq!(cx.update(|cx| store.read(cx).workspace), Workspace::Pipeline);
}

/// Recordings load once each; closing the active one switches to another, then to none, and
/// Explore is left with no views (its empty state), every view closable.
#[gpui_kit::test]
fn recordings_load_once_and_close(cx: &mut TestAppContext) {
    let (window, store, app) = open(cx);
    let rec = |name: &str| {
        Recording::new(
            SourceSet::single(Dataset::generate_synthetic(4, 1_000.0, 2.0)),
            Some(std::path::PathBuf::from(format!("/nonexistent/{name}.zarr"))),
        )
    };
    cx.update(|cx| store.update(cx, |s, cx| s.install(rec("a"), cx)));
    cx.update(|cx| store.update(cx, |s, cx| s.install(rec("b"), cx)));
    cx.update(|cx| store.update(cx, |s, cx| s.install(rec("a"), cx)));
    cx.run_until_parked();
    cx.update(|cx| {
        let names: Vec<String> = store.read(cx).recordings().map(|r| r.name.clone()).collect();
        assert_eq!(names, ["a.zarr", "b.zarr"], "each file once, the active first");
    });
    cx.update(|cx| store.update(cx, |s, cx| s.close_recording(None, cx)));
    cx.run_until_parked();
    cx.update(|cx| assert_eq!(store.read(cx).recording.as_ref().map(|r| r.name.clone()).as_deref(), Some("b.zarr")));
    cx.update(|cx| store.update(cx, |s, cx| s.close_recording(None, cx)));
    cx.run_until_parked();
    cx.update(|cx| assert!(store.read(cx).recording.is_none() && store.read(cx).loaded.is_empty()));
    assert!(views(cx, &app).is_empty(), "no recording, no views");
    cx.update_window(window, |_, window, cx| window.render_frame(cx)).unwrap();
}

/// Every view closes, the last one too (Explore then offers "Add view…"), and adding one
/// after that lays out the dock again.
#[gpui_kit::test]
fn every_view_closes(cx: &mut TestAppContext) {
    let (window, store, app) = open(cx);
    install(cx, &store);
    cx.update_window(window, |_, window, cx| window.render_frame(cx)).unwrap();
    let ex = explore(cx, &app);
    for vm in views(cx, &app) {
        let id = cx.update(|cx| vm.read(cx).id());
        cx.update(|cx| ex.update(cx, |ex, cx| ex.close(id, cx)));
        cx.run_until_parked();
    }
    assert!(views(cx, &app).is_empty(), "the last view closes too");
    cx.update_window(window, |_, window, cx| {
        window.render_frame(cx);
        assert!(window.try_find("explore-empty-add-view").is_some(), "the empty state offers Add view");
    })
    .unwrap();
    let source = cx.update(|cx| store.read(cx).sources().unwrap().default_entry().id.clone());
    cx.update(|cx| {
        ex.update(cx, |ex, cx| {
            ex.add_on(TimeViewKind::Traces, &source, cx);
        })
    });
    cx.run_until_parked();
    assert_eq!(views(cx, &app).len(), 1);
    cx.update_window(window, |_, window, cx| window.render_frame(cx)).unwrap();
}

/// Choosing a view's tab selects that view: the Inspector follows the selected view.
#[gpui_kit::test]
fn showing_a_tab_selects_its_view(cx: &mut TestAppContext) {
    use gpui_kit::base::dock::Panel as _;
    let (window, store, app) = open(cx);
    install(cx, &store);
    cx.update_window(window, |_, window, cx| window.render_frame(cx)).unwrap();
    let ex = explore(cx, &app);
    let source = cx.update(|cx| store.read(cx).sources().unwrap().default_entry().id.clone());
    cx.update(|cx| {
        ex.update(cx, |ex, cx| {
            ex.add_on(TimeViewKind::Traces, &source, cx);
        })
    });
    cx.run_until_parked();
    let first = views(cx, &app)[0].clone();
    cx.update(|cx| assert_ne!(ex.read(cx).focused.as_ref(), Some(&first), "the view just added is the focused one"));
    let id = cx.update(|cx| first.read(cx).id());
    cx.update_window(window, |_, window, cx| {
        let panel = app.read(cx).explore.read(cx).panels[&id].clone();
        panel.update(cx, |p, cx| {
            p.set_active(false, window, cx);
            p.set_active(true, window, cx);
        });
    })
    .unwrap();
    cx.run_until_parked();
    cx.update(|cx| assert_eq!(ex.read(cx).focused.as_ref(), Some(&first)));
}

/// "Add view or container": a view kind adds a view (Raster only with units), a container
/// arranges the views, Close and Esc close it, the arrow keys and Enter run a row.
#[gpui_kit::test]
fn add_view_or_container(cx: &mut TestAppContext) {
    let (window, store, app) = open(cx);
    install(cx, &store);
    let before = views(cx, &app).len();
    let explore = cx.update(|cx| app.read(cx).explore.clone());
    let dialog_open = |cx: &mut TestAppContext| {
        cx.update_window(window, |_, window, cx| {
            window.render_frame(cx);
            window.try_find("add-view-dialog").is_some()
        })
        .unwrap()
    };
    cx.update_window(window, |_, window, cx| {
        window.render_frame(cx);
        window.click("explore-add-view", cx);
    })
    .unwrap();
    cx.run_until_parked();
    assert!(dialog_open(cx), "Add view… opens the dialog");
    cx.update_window(window, |_, window, cx| window.click("add-view-kind-raster", cx)).unwrap();
    cx.run_until_parked();
    assert_eq!(views(cx, &app).len(), before, "no units: Raster adds nothing");
    cx.update_window(window, |_, window, cx| window.click("add-view-kind-heatmap", cx)).unwrap();
    cx.run_until_parked();
    assert_eq!(views(cx, &app).len(), before + 1, "a heatmap view");
    assert!(!dialog_open(cx), "adding closes the dialog");
    cx.update(|cx| explore.update(cx, |e, cx| e.set_add_dialog(true, cx)));
    cx.update_window(window, |_, window, cx| {
        window.render_frame(cx);
        window.click("add-container-grid", cx);
    })
    .unwrap();
    cx.run_until_parked();
    assert!(!dialog_open(cx));
    assert_eq!(views(cx, &app).len(), before + 1, "arranging keeps every view");
    cx.update(|cx| explore.update(cx, |e, cx| e.set_add_dialog(true, cx)));
    cx.update_window(window, |_, window, cx| {
        window.render_frame(cx);
        window.click("add-view-close", cx);
    })
    .unwrap();
    cx.run_until_parked();
    assert!(!dialog_open(cx), "Close closes it");
    // The keyboard: Esc closes; from the first row, ↑ wraps to the last it can run (Video), ↑
    // again to Heatmap (Raster has no units), and Enter adds it
    let open_with_click = |cx: &mut TestAppContext| {
        cx.update_window(window, |_, window, cx| {
            window.render_frame(cx);
            window.click("explore-add-view", cx);
        })
        .unwrap();
        cx.run_until_parked();
    };
    open_with_click(cx);
    cx.simulate_keystrokes(window, "escape");
    assert!(!dialog_open(cx), "Esc closes it");
    open_with_click(cx);
    let n = views(cx, &app).len();
    cx.simulate_keystrokes(window, "up up enter");
    cx.run_until_parked();
    assert!(!dialog_open(cx));
    assert_eq!(views(cx, &app).len(), n + 1, "↑ then Enter added a heatmap");
}

/// A remap at the head of a view's chain is what Explore shows: its order, without the
/// channels it drops.
#[gpui_kit::test]
fn explore_follows_a_leading_remap(cx: &mut TestAppContext) {
    let (window, store, _app) = open(cx);
    cx.update(|cx| {
        let ds = Dataset::generate_synthetic(8, 10_000.0, 2.0);
        store.update(cx, |s, cx| {
            s.install(Recording::new(SourceSet::single(ds), Some("/nonexistent/remap.zarr".into())), cx)
        });
    });
    cx.update_window(window, |_, window, cx| window.render_frame(cx)).unwrap();
    cx.run_until_parked();
    let source = cx.update(|cx| store.read(cx).sources().unwrap().default_entry().id.clone());
    let view = cx.update(|cx| store.update(cx, |s, cx| s.view_for_source(&source, cx))).expect("a view of the source");
    cx.update(|cx| {
        store
            .update(cx, |s, cx| s.execute(dspk_session::command::SessionCommand::SelectView { view: view.clone() }, cx))
            .unwrap()
    });
    cx.run_until_parked();
    let node =
        crate::screens::pipeline::channel_table::Rows { base: 0, inputs: vec![3, 1, 2], names: vec![None; 3] }.node();
    cx.update(|cx| {
        store
            .update(cx, |s, cx| {
                s.execute(dspk_session::command::SessionCommand::AddOp { view, node, index: Some(0), id: None }, cx)
            })
            .unwrap()
    });
    cx.run_until_parked();
    cx.update(|cx| assert_eq!(store.read(cx).selection(&source), &[3, 1, 2]));
}

/// Remaps anywhere in a chain preview as the pipeline runs them: between processing steps a
/// reorder (each channel still its own data), after the last one the channels shown (may
/// drop); between steps, dropping is refused.
#[gpui_kit::test]
fn explore_follows_remaps_anywhere(cx: &mut TestAppContext) {
    use crate::screens::pipeline::channel_table::Rows;
    use dspk_session::command::SessionCommand;
    let (window, store, _app) = open(cx);
    cx.update(|cx| {
        let ds = Dataset::generate_synthetic(8, 10_000.0, 2.0);
        store.update(cx, |s, cx| {
            s.install(Recording::new(SourceSet::single(ds), Some("/nonexistent/remaps.zarr".into())), cx)
        });
    });
    cx.update_window(window, |_, window, cx| window.render_frame(cx)).unwrap();
    cx.run_until_parked();
    let source = cx.update(|cx| store.read(cx).sources().unwrap().default_entry().id.clone());
    let view = cx.update(|cx| store.update(cx, |s, cx| s.view_for_source(&source, cx))).expect("a view");
    let run =
        |cx: &mut TestAppContext, cmd: SessionCommand| cx.update(|cx| store.update(cx, |s, cx| s.execute(cmd, cx)));
    run(cx, SessionCommand::SelectView { view: view.clone() }).unwrap();
    let scale = |a: f32| {
        serde_json::from_value::<dspk_pipeline::Node>(serde_json::json!({"op": "scale", "alpha": a, "beta": 0.0}))
            .unwrap()
    };
    let reverse = Rows { base: 0, inputs: (0..8).rev().collect(), names: vec![None; 8] }.node();
    for node in [scale(2.0), reverse, scale(1.0)] {
        run(cx, SessionCommand::AddOp { view: view.clone(), node, index: None, id: None }).unwrap();
    }
    cx.run_until_parked();
    cx.update(|cx| assert_eq!(store.read(cx).selection(&source), &[7, 6, 5, 4, 3, 2, 1, 0], "the reorder is shown"));
    let (preview, raw) = cx.update(|cx| {
        (
            store.read(cx).preview_of(&view).expect("a preview"),
            store.read(cx).sources().unwrap().get(&source).signal().clone(),
        )
    });
    for c in [0usize, 3, 7] {
        let (mut p, mut r) = (vec![0.0f32; 500], vec![0.0f32; 500]);
        preview.read(&[c], 5_000..5_500, &mut p).unwrap();
        raw.read(&[c], 5_000..5_500, &mut r).unwrap();
        assert!(
            p.iter().zip(&r).all(|(p, r)| (p - 2.0 * r).abs() < 1e-3 * r.abs().max(1.0)),
            "channel {c} carries its own data"
        );
    }
    // After the last processing step: keep the first two shown
    let keep = Rows { base: 0, inputs: vec![0, 1], names: vec![None; 2] }.node();
    run(cx, SessionCommand::AddOp { view: view.clone(), node: keep, index: None, id: None }).unwrap();
    cx.run_until_parked();
    cx.update(|cx| assert_eq!(store.read(cx).selection(&source), &[7, 6]));
    // Between processing steps, dropping is refused (no preview, the reason in the status)
    let drop = Rows { base: 0, inputs: vec![0, 1], names: vec![None; 2] }.node();
    run(cx, SessionCommand::AddOp { view: view.clone(), node: drop, index: Some(1), id: None }).unwrap();
    cx.run_until_parked();
    cx.update(|cx| {
        let s = store.read(cx);
        assert!(s.preview_of(&view).is_none());
        assert!(s.status.contains("keeps every channel"), "{}", s.status);
    });
}

/// A whitening op previews fitted on the view's signal (channels of about unit variance), the
/// fit in the background; an edit after it reuses the fit.
#[gpui_kit::test]
fn whitening_previews_fitted(cx: &mut TestAppContext) {
    use dspk_session::command::SessionCommand;
    let (window, store, _app) = open(cx);
    cx.update(|cx| {
        let ds = Dataset::generate_synthetic(6, 10_000.0, 4.0);
        store.update(cx, |s, cx| {
            s.install(Recording::new(SourceSet::single(ds), Some("/nonexistent/whiten.zarr".into())), cx)
        });
    });
    cx.update_window(window, |_, window, cx| window.render_frame(cx)).unwrap();
    cx.run_until_parked();
    let source = cx.update(|cx| store.read(cx).sources().unwrap().default_entry().id.clone());
    let view = cx.update(|cx| store.update(cx, |s, cx| s.view_for_source(&source, cx))).expect("a view");
    let add = |cx: &mut TestAppContext, op: serde_json::Value| {
        let node: dspk_pipeline::Node = serde_json::from_value(op).unwrap();
        cx.update(|cx| {
            store.update(cx, |s, cx| {
                s.execute(SessionCommand::AddOp { view: view.clone(), node, index: None, id: None }, cx)
            })
        })
        .unwrap();
        cx.run_until_parked();
    };
    let read = |cx: &mut TestAppContext| {
        // The fit runs in the background: the preview comes when it is done
        wait_long(cx, window, |cx| cx.update(|cx| store.read(cx).preview_of(&view).is_some()));
        let preview = cx.update(|cx| store.read(cx).preview_of(&view)).expect("a preview");
        let mut x = vec![0.0f32; 6 * 20_000];
        preview.read(&[0, 1, 2, 3, 4, 5], 10_000..30_000, &mut x).unwrap();
        x
    };
    add(cx, serde_json::json!({"op": "iir", "band": "highpass", "cutoff": [100.0]}));
    add(cx, serde_json::json!({"op": "whiten"}));
    let x = read(cx);
    for c in 0..6 {
        let row = &x[c * 20_000..(c + 1) * 20_000];
        let mean = row.iter().map(|&v| v as f64).sum::<f64>() / row.len() as f64;
        let var = row.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / row.len() as f64;
        assert!((var - 1.0).abs() < 0.3, "channel {c}: variance {var:.3}");
    }
    add(cx, serde_json::json!({"op": "scale", "alpha": 2.0, "beta": 0.0}));
    let y = read(cx);
    assert!(
        x.iter().zip(&y).all(|(a, b)| (2.0 * a - b).abs() < 1e-4 * a.abs().max(1.0)),
        "the same fit after an edit downstream"
    );
}

#[gpui_kit::test]
fn start_screen_then_workspaces(cx: &mut TestAppContext) {
    let (window, store, _) = open(cx);
    cx.update_window(window, |_, window, cx| {
        window.render_frame(cx);
        assert!(window.try_find("start-screen").is_some(), "no recording: the start screen");
        window.click("workspace-sorting", cx);
    })
    .unwrap();
    cx.run_until_parked();
    cx.update(|cx| assert_eq!(store.read(cx).workspace, Workspace::Sorting));
    cx.update_window(window, |_, window, cx| {
        window.render_frame(cx);
        assert!(window.try_find("planned-workspace").is_some(), "a workspace still to come says what it will hold");
        assert!(window.try_find("start-screen").is_none());
        window.click("workspace-explore", cx);
    })
    .unwrap();
    cx.run_until_parked();
    cx.update(|cx| assert_eq!(store.read(cx).workspace, Workspace::Explore));
}

/// A job's graph nodes: running while it runs, then done (or failed); a job refused because
/// another runs marks nothing.
#[gpui_kit::test]
fn jobs_mark_their_nodes(cx: &mut TestAppContext) {
    use crate::data::jobs::{Cancel, JobMessage};
    use crate::data::store::NodeRun;
    let (_window, store, _app) = open(cx);
    cx.update(|cx| {
        store.update(cx, |s, cx| {
            let (tx, rx) = std::sync::mpsc::channel::<Box<dyn Fn(JobMessage) + Send + Sync>>();
            assert!(s.start_job_on(
                ["read".to_string(), "iir".to_string()],
                "test",
                move |send| {
                    let _ = tx.send(send);
                    Cancel::default()
                },
                |_, _, _| {},
                cx
            ));
            assert!(matches!(s.node_status.get("iir"), Some(NodeRun::Running { .. })));
            // Another job while this one runs: refused, nothing marked
            assert!(!s.start_job_on(["other".to_string()], "second", |_| Cancel::default(), |_, _, _| {}, cx));
            let send = rx.recv().unwrap();
            send(JobMessage::Progress("Writing 40 %".into(), Some(0.4)));
            send(JobMessage::Done(std::path::PathBuf::from("/tmp/out.zarr")));
        })
    });
    cx.run_until_parked();
    cx.update(|cx| {
        let s = store.read(cx);
        assert!(matches!(s.node_status.get("read"), Some(NodeRun::Done { .. })), "{:?}", s.node_status);
        assert!(matches!(s.node_status.get("iir"), Some(NodeRun::Done { .. })));
        assert!(!s.node_status.contains_key("other"));
    });
    // A failure marks the job's nodes failed
    cx.update(|cx| {
        store.update(cx, |s, cx| {
            assert!(s.start_job_on(
                ["iir".to_string()],
                "failing",
                |send| {
                    send(JobMessage::Failed("disk full".into()));
                    Cancel::default()
                },
                |_, _, _| {},
                cx
            ));
        })
    });
    cx.run_until_parked();
    cx.update(|cx| assert_eq!(store.read(cx).node_status.get("iir"), Some(&NodeRun::Failed("disk full".into()))));
}

#[gpui_kit::test]
fn pipeline_canvas_shows_and_edits_the_graph(cx: &mut TestAppContext) {
    use dspk_session::command::SessionCommand;
    use dspk_session::session::RecordingRef;
    let (window, store, app) = open(cx);
    cx.update(|cx| {
        store.update(cx, |s, cx| {
            let recording = RecordingRef {
                path: "/data/rec.bin".into(),
                source: None,
                channels: None,
                start_sec: None,
                end_sec: None,
            };
            // The Pipeline shows the open recording's chains
            let ds = Dataset::generate_synthetic(4, 1_000.0, 2.0);
            s.install(Recording::new(SourceSet::single(ds), Some("/data/rec.bin".into())), cx);
            s.execute(SessionCommand::OpenView { recording, name: None }, cx).unwrap();
            s.set_workspace(Workspace::Pipeline, cx);
        })
    });
    cx.run_until_parked();
    for _ in 0..2 {
        cx.update_window(window, |_, window, cx| window.render_frame(cx)).unwrap();
        cx.run_until_parked();
    }
    cx.update_window(window, |_, window, cx| {
        window.render_frame(cx);
        assert!(window.try_find("pipeline-canvas-zoom-in").is_some(), "the Pipeline workspace is kitchen's canvas");
    })
    .unwrap();
    // The canvas draws kitchen's document: the recording a source, its view a shown output
    let doc = cx.update(|cx| app.read(cx).pipeline.read(cx).workspace().read(cx).doc().clone());
    cx.update(|cx| {
        let p = doc.read(cx).pipeline();
        assert!(p.sources.contains_key("s1"), "{:?}", p.sources);
        assert!(p.outputs.contains_key("view:v1"), "{:?}", p.outputs);
    });
    // An operation from the catalogue (the Process menu) goes into the session's graph
    cx.update_window(window, |_, window, cx| {
        let pipeline = app.read(cx).pipeline.clone();
        let template = crate::screens::pipeline::catalog::catalog()
            .into_iter()
            .find(|c| c.name == "Filter")
            .expect("a Filter family")
            .items[0]
            .template
            .clone();
        pipeline.update(cx, |p, cx| p.add(&template, window, cx));
    })
    .unwrap();
    cx.run_until_parked();
    cx.update(|cx| {
        let g = &store.read(cx).doc.graph;
        assert_eq!(g.nodes.len(), 3, "{:?}", g.nodes.iter().map(|n| &n.id).collect::<Vec<_>>());
        assert!(g.node("iir").is_some(), "the band-pass went in as op `iir`");
    });
    // Undo on the canvas is the session's
    cx.update(|cx| doc.update(cx, |d, cx| d.undo(cx)));
    cx.run_until_parked();
    assert!(cx.update(|cx| store.read(cx).doc.graph.node("iir").is_none()), "undone in the session");
    cx.update(|cx| store.update(cx, |s, cx| s.undo(true, cx)));
    cx.run_until_parked();
    // A built-in recipe (a group of ops) is one card: the session takes the recipe first
    cx.update(|cx| {
        let pipeline = app.read(cx).pipeline.clone();
        let recipe = dspk_session::recipe::builtin().into_iter().next().expect("a built-in recipe");
        pipeline.update(cx, |p, cx| p.add_recipe(recipe, cx));
    });
    cx.run_until_parked();
    let recipe_node = cx.update(|cx| {
        store
            .read(cx)
            .doc
            .graph
            .nodes
            .iter()
            .find(|n| matches!(n.kind, dspk_session::graph::NodeKind::Recipe { .. }))
            .map(|n| n.id.clone())
    });
    let recipe_node = recipe_node.expect("the recipe went into the graph as one node");
    cx.update(|cx| {
        let op = doc.read(cx).pipeline().nodes.get(&recipe_node).map(|n| n.op.clone());
        assert!(op.is_some_and(|o| o.starts_with("recipe:")), "one card on the canvas, a recipe use");
    });
}

#[gpui_kit::test]
fn views_render_and_follow_one_timeline(cx: &mut TestAppContext) {
    let (window, store, app) = open(cx);
    install(cx, &store);
    assert_eq!(views(cx, &app).len(), 2, "default layout: traces over heatmap");
    let vs = views(cx, &app);
    let kinds: Vec<TimeViewKind> = cx.update(|cx| vs.iter().map(|v| v.read(cx).view.kind).collect());
    assert_eq!(kinds, vec![TimeViewKind::Traces, TimeViewKind::Heatmap]);
    // Both are laid out side by side in the dock and get a frame
    wait_until(cx, window, |cx| all_drawn_for_window(cx, &store, &app));
    cx.update_window(window, |_, window, _| {
        for id in [1usize, 2] {
            let b = window.find(("time-view", id)).bounds().size;
            assert!(b.width > px(300.) && b.height > px(100.), "view {id}: {b:?}");
        }
        // One panel per side: Channels, the Inspector (the default right panel), the timeline
        for id in ["channels-panel", "inspector-panel", "timeline-panel"] {
            assert!(window.try_find(id).is_some(), "{id} on screen");
        }
    })
    .unwrap();

    // Moving the shared window redraws every view for it
    cx.update(|cx| store.update(cx, |s, cx| s.pan_time(1.0, cx)));
    cx.update(|cx| assert!((store.read(cx).timeline.window_start_sec - 1.0).abs() < 1e-9));
    wait_until(cx, window, |cx| all_drawn_for_window(cx, &store, &app));

    // Zooming keeps the time under the anchor
    cx.update(|cx| store.update(cx, |s, cx| s.zoom_at(0.5, 0.5, cx)));
    cx.update(|cx| {
        let tl = &store.read(cx).timeline;
        assert!((tl.visible_window_sec - 0.05).abs() < 1e-9 && (tl.window_start_sec - 1.025).abs() < 1e-9, "{tl:?}");
    });
    wait_until(cx, window, |cx| all_drawn_for_window(cx, &store, &app));
}
