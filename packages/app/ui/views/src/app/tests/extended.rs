use super::*;

#[gpui_kit::test]
fn add_view_selection_and_docks(cx: &mut TestAppContext) {
    let (window, store, app) = open(cx);
    install(cx, &store);
    wait_until(cx, window, |cx| all_drawn_for_window(cx, &store, &app));

    // A third view joins the dock beside the focused one and renders too
    let registry = cx.update(|cx| app.read(cx).registry.clone());
    cx.update_window(window, |_, window, cx| registry.run("view.add_traces", serde_json::Value::Null, window, cx))
        .unwrap()
        .unwrap();
    cx.run_until_parked();
    assert_eq!(views(cx, &app).len(), 3);
    wait_until(cx, window, |cx| all_drawn_for_window(cx, &store, &app));
    cx.update_window(window, |_, window, _| assert!(window.try_find(("time-view", 3usize)).is_some())).unwrap();

    // One selection per source: every view of it follows
    cx.update(|cx| store.update(cx, |s, cx| s.select_ranges("main", "2-5, 9", cx).unwrap()));
    cx.run_until_parked();
    let vs = views(cx, &app);
    cx.update(|cx| {
        for v in &vs {
            assert_eq!(v.read(cx).view.selection, vec![2, 3, 4, 5, 9]);
        }
    });
    assert!(cx.update(|cx| store.update(cx, |s, cx| s.select_ranges("main", "40", cx))).is_err(), "out of range");

    // The sides open and close: the icon bar at the left edge, and the panel's hide button
    let explore = cx.update(|cx| app.read(cx).explore.clone());
    let open = |cx: &mut TestAppContext| cx.update(|cx| explore.read(cx).is_side_open(DockPlacement::Left));
    cx.update_window(window, |_, window, cx| registry.run("view.channels", serde_json::Value::Null, window, cx))
        .unwrap()
        .unwrap();
    cx.run_until_parked();
    assert!(!open(cx));
    cx.update_window(window, |_, window, cx| {
        window.render_frame(cx);
        assert!(window.try_find("channels-panel").is_none(), "a hidden side hides its panel");
        let rail = window.find("rail-channels").bounds();
        assert!(rail.origin.x < px(40.), "icon bar at the window's left edge: {rail:?}");
        window.click("rail-channels", cx);
    })
    .unwrap();
    cx.run_until_parked();
    assert!(open(cx));
    cx.update_window(window, |_, window, cx| {
        window.render_frame(cx);
        window.click("dspk-app.channels.toggle", cx);
    })
    .unwrap();
    cx.run_until_parked();
    assert!(!open(cx));
    // The right bar: the Inspector shows by default; its icon hides the side, and shows it again
    let right = |cx: &mut TestAppContext| cx.update(|cx| explore.read(cx).is_side_open(DockPlacement::Right));
    assert!(right(cx));
    cx.update_window(window, |_, window, cx| {
        window.render_frame(cx);
        window.click("rail-inspector", cx);
    })
    .unwrap();
    cx.run_until_parked();
    assert!(!right(cx));
    cx.update_window(window, |_, window, cx| {
        window.render_frame(cx);
        assert!(window.try_find("inspector-panel").is_none());
        window.click("rail-inspector", cx);
    })
    .unwrap();
    cx.run_until_parked();
    cx.update_window(window, |_, window, cx| {
        window.render_frame(cx);
        assert!(
            window.try_find("inspector-panel").is_some(),
            "the inspector: one panel for view, display and processing"
        );
    })
    .unwrap();
}

/// Second pixel of the top row of the traces view's frame (BGRA): background (the first column
/// can hold the grid line of the 0 s tick; a heatmap's pixels are all data).
fn corner_pixels(cx: &mut TestAppContext, app: &Entity<DspApp>) -> Vec<Option<[u8; 4]>> {
    let vs = views(cx, app);
    cx.update(|cx| {
        vs.iter()
            .take(1)
            .map(|v| v.read(cx).shown.as_ref().and_then(|s| s.image.as_bytes(0)).map(|b| [b[4], b[5], b[6], b[7]]))
            .collect()
    })
}

#[gpui_kit::test]
fn theme_switch_redraws_plots(cx: &mut TestAppContext) {
    let (window, store, app) = open(cx);
    install(cx, &store);
    // Start dark, whatever the test platform's appearance
    cx.update_window(window, |_, window, cx| {
        app.update(cx, |a, cx| DspApp::apply_theme(&a.store, Some(true), window, cx))
    })
    .unwrap();
    let dark = crate::ui::theme::palette::Palette::DARK.background;
    wait_until(cx, window, |cx| corner_pixels(cx, &app).iter().all(|p| *p == Some([dark.b, dark.g, dark.r, 255])));

    // The look is the process's: a test starting beside this one may set it just before the
    // button flips it, so the switch to light may take another click
    for _ in 0..20 {
        cx.update_window(window, |_, window, cx| {
            window.render_frame(cx);
            crate::ui::theme::configure(Some(true), None, window);
            window.click("title-theme", cx);
        })
        .unwrap();
        cx.run_until_parked();
        if cx.update(|cx| store.read(cx).session.dark) == Some(false) {
            break;
        }
    }
    cx.update(|cx| {
        assert_eq!(store.read(cx).session.dark, Some(false), "the choice is saved");
        assert!(!store.read(cx).palette().dark);
    });
    wait_until(cx, window, |cx| corner_pixels(cx, &app).iter().all(|p| *p == Some([255, 255, 255, 255])));

    // Dark plots in the light theme
    cx.update(|cx| store.update(cx, |s, cx| s.set_dark_plots(true, cx)));
    wait_until(cx, window, |cx| corner_pixels(cx, &app).iter().all(|p| *p == Some([dark.b, dark.g, dark.r, 255])));
}

#[gpui_kit::test]
fn zoomed_out_views_fill_from_one_background_pyramid(cx: &mut TestAppContext) {
    let (window, store, app) = open(cx);
    install(cx, &store);
    wait_until(cx, window, |cx| all_drawn_for_window(cx, &store, &app));
    // The whole 10 s recording in one window: far more samples than pixels
    cx.update(|cx| store.update(cx, |s, cx| s.set_window(0.0, 10.0, cx)));
    wait_until(cx, window, |cx| {
        cx.update(|cx| store.read(cx).pyramids.get("main").is_some_and(|&(done, total)| done == total))
    });
    cx.update(|cx| {
        assert_eq!(store.read(cx).pyramids.len(), 1, "one pyramid for the source both views show");
        assert!(store.read(cx).pyramid_status().is_none(), "nothing left to build");
        assert!(
            store.read(cx).pyramid_label().is_none_or(|l| l.starts_with("Overview ready")),
            "at most the notice that it is ready"
        );
        let ds = store.read(cx).sources().unwrap().get("main");
        let p = ds.signal().progress();
        assert_eq!(p.done, p.total);
    });
    wait_until(cx, window, |cx| all_drawn_for_window(cx, &store, &app));
}

/// Test formats: `*.twosource` (in memory: `array`, 16 channels, and `emg`, 2 channels, at
/// 10 kHz for 60 s) and the formats of dspk-synapse (NWB, SpikeGLX…), as the app's plugin.
struct TestFormats;

impl TestFormats {
    fn memory(id: &str) -> dspk_ops::base::MemoryRecording {
        let (channels, rate, samples) = (if id == "emg" { 2 } else { 16 }, 10_000.0, 600_000);
        let data: Vec<f32> = (0..channels * samples)
            .map(|i| (((i % samples) as f32) * 0.05 * (1 + i / samples) as f32).sin() * 100.0)
            .collect();
        dspk_ops::base::MemoryRecording::new(id, data, channels, rate).unwrap()
    }
}

impl crate::plugin::SourceOpener for TestFormats {
    fn reads(&self, path: &std::path::Path) -> bool {
        path.extension().is_some_and(|e| e == "twosource") || dspk_synapse::io::detect(path).is_ok()
    }
    fn sources(&self, path: &std::path::Path) -> dspk_ops::base::DspResult<Vec<dspk::io::SourceEntry>> {
        if path.extension().is_some_and(|e| e == "twosource") {
            return Ok(["array", "emg"]
                .iter()
                .map(|id| {
                    let mut e = dspk::io::core::single_source(&Self::memory(id));
                    e.id = id.to_string();
                    e.name = id.to_uppercase();
                    e
                })
                .collect());
        }
        dspk_synapse::io::sources(path)
    }
    fn open(
        &self,
        path: &std::path::Path,
        id: &str,
    ) -> dspk_ops::base::DspResult<Box<dyn dspk_ops::base::RecordingSource>> {
        if path.extension().is_some_and(|e| e == "twosource") {
            return Ok(Box::new(Self::memory(id)));
        }
        dspk_synapse::io::open_source(path, id)
    }
}

impl crate::plugin::AppPlugin for TestFormats {
    fn id(&self) -> &'static str {
        "test-formats"
    }
    fn name(&self) -> &'static str {
        "Test formats"
    }
}

impl crate::plugin::Sources for TestFormats {
    fn opener(&self) -> Option<&dyn crate::plugin::SourceOpener> {
        Some(self)
    }
}

/// Registers [`TestFormats`] (once per test binary).
pub(super) fn test_formats() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| crate::plugin::register(vec![std::sync::Arc::new(TestFormats)]));
}

/// As [`wait_until`], for a real file (up to two minutes).
pub(super) fn wait_long(
    cx: &mut TestAppContext,
    window: AnyWindowHandle,
    mut done: impl FnMut(&mut TestAppContext) -> bool,
) {
    cx.executor().allow_parking();
    for _ in 0..12_000 {
        cx.update_window(window, |_, window, cx| window.render_frame(cx)).unwrap();
        cx.run_until_parked();
        if done(cx) {
            return;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    panic!("timed out");
}

/// A view of a source that is closed, or switched to another source, leaves nothing behind in
/// the session (Pipeline) unless it holds work: a view with ops stays.
#[gpui_kit::test]
fn closed_views_leave_no_trace_unless_they_hold_work(cx: &mut TestAppContext) {
    use dspk_session::command::SessionCommand;
    test_formats();
    let dir = test_dir("release");
    let path = dir.join("release.twosource");
    std::fs::write(&path, b"").unwrap();
    let (window, store, app) = open(cx);
    cx.update(|cx| store.update(cx, |s, cx| s.open(path.clone(), cx)));
    wait_long(cx, window, |cx| cx.update(|cx| store.read(cx).recording.is_some()));
    let ex = explore(cx, &app);
    let sessions = |cx: &mut TestAppContext| {
        cx.update(|cx| {
            store.read(cx).doc.views.iter().map(|v| v.recording.source.clone().unwrap_or_default()).collect::<Vec<_>>()
        })
    };
    let count = |cx: &mut TestAppContext, src: &str| sessions(cx).iter().filter(|s| *s == src).count();
    // An untouched view of EMG, closed: gone from the session
    let vm = cx.update(|cx| ex.update(cx, |ex, cx| ex.add_on(TimeViewKind::Traces, "emg", cx)));
    wait_long(cx, window, |cx| cx.update(|cx| !vm.read(cx).view.doc_view.is_empty()));
    assert_eq!(count(cx, "emg"), 1);
    let id = cx.update(|cx| vm.read(cx).id());
    cx.update(|cx| ex.update(cx, |ex, cx| ex.removed(id, cx)));
    cx.run_until_parked();
    assert_eq!(count(cx, "emg"), 0, "closing an untouched view removes it: {:?}", sessions(cx));
    // Switched to another source: the old one goes the same way
    let vm = cx.update(|cx| ex.update(cx, |ex, cx| ex.add_on(TimeViewKind::Traces, "emg", cx)));
    wait_long(cx, window, |cx| cx.update(|cx| !vm.read(cx).view.doc_view.is_empty()));
    cx.update(|cx| vm.update(cx, |vm, cx| vm.set_source("array", cx)));
    cx.run_until_parked();
    assert_eq!(count(cx, "emg"), 0, "switching away removes it");
    // A view with work stays when closed
    cx.update(|cx| vm.update(cx, |vm, cx| vm.set_source("emg", cx)));
    wait_long(cx, window, |cx| cx.update(|cx| !vm.read(cx).view.doc_view.is_empty()));
    let doc_view = cx.update(|cx| vm.read(cx).view.doc_view.clone());
    let node: dspk_pipeline::Node = serde_json::from_value(serde_json::json!({"op": "rectify"})).unwrap();
    cx.update(|cx| {
        store.update(cx, |s, cx| s.execute(SessionCommand::AddOp { view: doc_view, node, index: None, id: None }, cx))
    })
    .unwrap();
    // Drawn with the op (the device open) before the view closes: a process must not exit
    // while a render thread is still opening the device (the driver's libraries unload under it)
    cx.update(|cx| vm.update(cx, |vm, _| vm.shown = None));
    cx.update(|cx| store.update(cx, |s, cx| s.redraw(cx)));
    wait_long(cx, window, |cx| cx.update(|cx| vm.read(cx).shown.is_some()));
    let id = cx.update(|cx| vm.read(cx).id());
    cx.update(|cx| ex.update(cx, |ex, cx| ex.removed(id, cx)));
    cx.run_until_parked();
    assert_eq!(count(cx, "emg"), 1, "its processing is kept");
}

/// The ops of the bug report: a band-pass, CMR, Teager–Kaiser energy, a 20 Hz low-pass.
fn report_chain() -> Vec<dspk_pipeline::Node> {
    serde_json::from_str(
        r#"[
        {"op": "iir", "band": "bandpass", "cutoff": [300.0, 3000.0], "order": 5, "design": "butterworth", "mode": "forward_backward", "start": "rest"},
        {"op": "cmr"},
        {"op": "teager_kaiser", "edge": "reflect"},
        {"op": "iir", "band": "lowpass", "cutoff": [20.0], "order": 5, "design": "butterworth", "mode": "forward_backward", "start": "rest"}]"#,
    )
    .unwrap()
}

/// Opens `path`, shows its `source` (not the default one) in a new view, focuses it and adds
/// the report's ops one by one: after each, the view's preview exists, a window of `window_s`
/// seconds reads processed (not raw) within `limit_s`, and the view draws.
fn ops_on_a_second_source(
    cx: &mut TestAppContext,
    path: std::path::PathBuf,
    source: &str,
    window_s: f64,
    limit_s: f64,
) {
    use dspk_session::command::SessionCommand;
    test_formats();
    let (window, store, app) = open(cx);
    cx.update(|cx| store.update(cx, |s, cx| s.open(path.clone(), cx)));
    wait_long(cx, window, |cx| cx.update(|cx| store.read(cx).opening.is_none()));
    cx.update(|cx| assert!(store.read(cx).recording.is_some(), "{}", store.read(cx).status));
    cx.update(|cx| assert_ne!(store.read(cx).sources().unwrap().default_entry().id, source, "a second source"));
    let ex = explore(cx, &app);
    let vm = cx.update(|cx| ex.update(cx, |ex, cx| ex.add_on(TimeViewKind::Traces, source, cx)));
    wait_long(cx, window, |cx| cx.update(|cx| !vm.read(cx).view.doc_view.is_empty()));
    let view = cx.update(|cx| vm.read(cx).view.doc_view.clone());
    cx.update(|cx| ex.update(cx, |ex, cx| ex.focus(vm.clone(), cx)));
    cx.run_until_parked();
    cx.update(|cx| {
        assert_eq!(store.read(cx).doc.active_view.as_deref(), Some(view.as_str()), "the focused view is the one edited")
    });
    for node in report_chain() {
        let name = format!("{node:?}");
        cx.update(|cx| {
            store
                .update(cx, |s, cx| {
                    s.execute(SessionCommand::AddOp { view: view.clone(), node, index: None, id: None }, cx)
                })
                .unwrap()
        });
        cx.run_until_parked();
        let (preview, status, raw) = cx.update(|cx| {
            let s = store.read(cx);
            (s.preview_of(&view), s.status.clone(), s.sources().unwrap().get(source).signal().clone())
        });
        let preview = preview.unwrap_or_else(|| panic!("no preview after {name}; status: {status}"));
        let rate = preview.info().sample_rate_hz();
        let n = ((window_s * rate) as u64).min(preview.info().samples);
        let v = dspk::view::View { channels: vec![0, 1], start: 0, end: n, width: 2000 };
        let (mut a, mut b) = (dspk::view::Envelope::Samples(Vec::new()), dspk::view::Envelope::Samples(Vec::new()));
        let t0 = web_time::Instant::now();
        preview.view(&v, &mut a).unwrap();
        let took = t0.elapsed().as_secs_f64();
        eprintln!("{name}: {window_s} s window in {:.0} ms", took * 1e3);
        assert!(took < limit_s, "{name}: the preview took {took:.1} s");
        raw.view(&v, &mut b).unwrap();
        assert_ne!(a, b, "{name}: the view shows the processed signal");
        // The view draws the processed signal
        cx.update(|cx| vm.update(cx, |vm, _| vm.shown = None));
        cx.update(|cx| store.update(cx, |s, cx| s.redraw(cx)));
        wait_long(cx, window, |cx| cx.update(|cx| vm.read(cx).shown.is_some()));
    }
}

/// Ops edited on a view of a file's second source preview there, at once, after every edit.
#[gpui_kit::test]
fn ops_preview_on_a_second_source(cx: &mut TestAppContext) {
    // The sources are in memory; the file only has to exist (the views' caches key on it)
    let dir = test_dir("two");
    let path = dir.join("two.twosource");
    std::fs::write(&path, b"").unwrap();
    ops_on_a_second_source(cx, path, "emg", 30.0, 60.0);
}

/// An op added on the Pipeline canvas (a node after the recording, wired into the view, as the
/// canvas does) shows in Explore's view at once, back on Explore, without reopening anything.
#[gpui_kit::test]
fn pipeline_edits_show_in_explore(cx: &mut TestAppContext) {
    use dspk_session::command::SessionCommand;
    use dspk_session::graph::NodeKind;
    test_formats();
    let dir = test_dir("canvas");
    let path = dir.join("canvas.twosource");
    std::fs::write(&path, b"").unwrap();
    let (window, store, app) = open(cx);
    cx.update(|cx| store.update(cx, |s, cx| s.open(path.clone(), cx)));
    wait_long(cx, window, |cx| cx.update(|cx| store.read(cx).recording.is_some()));
    let vm = views(cx, &app).into_iter().next().expect("an Explore view");
    wait_long(cx, window, |cx| cx.update(|cx| !vm.read(cx).view.doc_view.is_empty()));
    let view = cx.update(|cx| vm.read(cx).view.doc_view.clone());
    eprintln!(
        "explore draws {view}; active {:?}; views {:?}",
        cx.update(|cx| store.read(cx).doc.active_view.clone()),
        cx.update(|cx| store.read(cx).doc.views.iter().map(|v| v.id.clone()).collect::<Vec<_>>())
    );
    cx.update(|cx| store.update(cx, |s, cx| s.set_workspace(crate::navigation::route::Workspace::Pipeline, cx)));
    cx.run_until_parked();
    // The canvas: a node after the view's recording, then wired into the view
    let source = cx.update(|cx| store.read(cx).doc.graph.input(&view).map(str::to_string)).expect("the view's input");
    let node: dspk_pipeline::Node =
        serde_json::from_value(serde_json::json!({"op": "scale", "alpha": 3.0, "beta": 0.0})).unwrap();
    cx.update(|cx| {
        store.update(cx, |s, cx| {
            s.execute(
                SessionCommand::AddNode {
                    kind: NodeKind::Op { enabled: true, node },
                    x: 0.0,
                    y: 0.0,
                    id: Some("triple".into()),
                    after: Some(source.clone()),
                },
                cx,
            )
        })
    })
    .unwrap();
    cx.update(|cx| {
        store.update(cx, |s, cx| s.execute(SessionCommand::Connect { from: "triple".into(), to: view.clone() }, cx))
    })
    .unwrap();
    cx.run_until_parked();
    let ops = cx.update(|cx| store.read(cx).doc.view(&view).map(|v| v.ops.len()));
    assert_eq!(ops, Some(1), "the view's chain has the op");
    assert!(
        cx.update(|cx| store.read(cx).preview_of(&view).is_some()),
        "a preview of the edited view; status: {}",
        cx.update(|cx| store.read(cx).status.clone())
    );
    // Back on Explore: the view draws the preview
    cx.update(|cx| vm.update(cx, |vm, _| vm.shown = None));
    cx.update(|cx| store.update(cx, |s, cx| s.set_workspace(crate::navigation::route::Workspace::Explore, cx)));
    wait_long(cx, window, |cx| cx.update(|cx| vm.read(cx).shown.is_some()));
    let drawn = cx.update(|cx| vm.read(cx).shown_view(store.read(cx)).map(|v| v.id.clone()));
    assert_eq!(drawn.as_deref(), Some(view.as_str()), "Explore draws the edited view");
}

/// A chain built in the Pipeline from scratch (the recording added again, an op, a new view)
/// is what Explore draws at once: the view the recording opened with, empty, leaves.
#[gpui_kit::test]
fn a_chain_built_in_the_pipeline_shows_in_explore(cx: &mut TestAppContext) {
    use dspk_session::command::{SessionCommand, view_kind};
    use dspk_session::graph::NodeKind;
    test_formats();
    let dir = test_dir("built");
    let path = dir.join("built.twosource");
    std::fs::write(&path, b"").unwrap();
    let (window, store, app) = open(cx);
    cx.update(|cx| store.update(cx, |s, cx| s.open(path.clone(), cx)));
    wait_long(cx, window, |cx| cx.update(|cx| store.read(cx).recording.is_some()));
    let vm = views(cx, &app).into_iter().next().expect("an Explore view");
    wait_long(cx, window, |cx| cx.update(|cx| !vm.read(cx).view.doc_view.is_empty()));
    let first = cx.update(|cx| vm.read(cx).view.doc_view.clone());
    let recording = cx.update(|cx| store.read(cx).doc.view(&first).unwrap().recording.clone());
    cx.update(|cx| store.update(cx, |s, cx| s.set_workspace(crate::navigation::route::Workspace::Pipeline, cx)));
    // As the canvas: the open recording, a node after it, a view after that
    let node: dspk_pipeline::Node =
        serde_json::from_value(serde_json::json!({"op": "scale", "alpha": 3.0, "beta": 0.0})).unwrap();
    cx.update(|cx| {
        store.update(cx, |s, cx| {
            s.execute(
                SessionCommand::AddNode {
                    kind: NodeKind::Source { recording },
                    x: 0.0,
                    y: 300.0,
                    id: Some("mine".into()),
                    after: None,
                },
                cx,
            )
            .unwrap();
            s.execute(
                SessionCommand::AddNode {
                    kind: NodeKind::Op { enabled: true, node },
                    x: 260.0,
                    y: 300.0,
                    id: Some("triple".into()),
                    after: Some("mine".into()),
                },
                cx,
            )
            .unwrap();
            s.execute(
                SessionCommand::AddNode {
                    kind: view_kind("Mine".into()),
                    x: 520.0,
                    y: 300.0,
                    id: Some("shown".into()),
                    after: Some("triple".into()),
                },
                cx,
            )
            .unwrap();
        })
    });
    cx.run_until_parked();
    cx.update(|cx| store.update(cx, |s, cx| s.set_workspace(crate::navigation::route::Workspace::Explore, cx)));
    wait_long(cx, window, |cx| cx.update(|cx| vm.read(cx).view.doc_view == "shown"));
    cx.run_until_parked();
    let s = cx.update(|cx| {
        (
            store.read(cx).doc.active_view.clone(),
            store.read(cx).doc.view(&first).is_some(),
            store.read(cx).preview_of("shown").is_some(),
        )
    });
    assert_eq!(s, (Some("shown".into()), false, true), "the new chain is active and previewed; the empty view left");
}

/// As the app starts on the Kilosort4 sample with a session document whose chain is already
/// there: an op added on the canvas, then one edited, each shows in Explore's view.
#[gpui_kit::test]
#[ignore = "needs datasets/kilosort4/ZFM-02370_mini.imec0.ap.short.bin"]
fn pipeline_edits_on_the_kilosort_sample(cx: &mut TestAppContext) {
    use dspk_session::command::SessionCommand;
    use dspk_session::graph::NodeKind;
    let root = std::path::PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../../../.."));
    let path = std::fs::canonicalize(root.join("../datasets/kilosort4/ZFM-02370_mini.imec0.ap.short.bin")).unwrap();
    let dir = test_dir("kilosort-sample");
    let doc = dir.join("start-session.json");
    let chain = serde_json::json!({"dspk_session": dspk_session::session::SESSION_VERSION, "graph": {"nodes": [
        {"id": "s3", "kind": {"type": "source", "recording": {"path": path, "source": "main"}}},
        {"id": "iir", "kind": {"type": "op", "node": {"op": "iir", "band": "highpass", "cutoff": [300.0]}}},
        {"id": "v1", "kind": {"type": "view", "name": "ZFM"}}],
        "edges": [{"from": "s3", "to": "iir"}, {"from": "iir", "to": "v1"}]}, "active_view": "v1"});
    std::fs::write(&doc, chain.to_string()).unwrap();
    let (window, store, app) = open(cx);
    cx.update(|cx| store.update(cx, |s, cx| s.attach_document(doc.clone(), cx)));
    cx.update(|cx| store.update(cx, |s, cx| s.open(path.clone(), cx)));
    wait_long(cx, window, |cx| cx.update(|cx| store.read(cx).recording.is_some()));
    let vm = views(cx, &app).into_iter().next().expect("an Explore view");
    wait_long(cx, window, |cx| cx.update(|cx| !vm.read(cx).view.doc_view.is_empty()));
    let view = cx.update(|cx| vm.read(cx).view.doc_view.clone());
    let state = |cx: &mut TestAppContext| {
        cx.update(|cx| {
            let s = store.read(cx);
            format!(
                "explore draws {view}; active {:?}; views {:?}; preview {}; status {}",
                s.doc.active_view,
                s.doc.views.iter().map(|v| (v.id.clone(), v.ops.len())).collect::<Vec<_>>(),
                s.preview_of(&view).is_some(),
                s.status
            )
        })
    };
    eprintln!("start: {}", state(cx));
    assert_eq!(view, "v1", "Explore draws the document's view of the file");
    let first = cx.update(|cx| store.read(cx).preview_of(&view)).expect("a preview of the chain at start");
    let read = |p: &std::sync::Arc<dyn dspk::view::SignalBackend>| {
        let mut x = vec![0.0f32; 2 * 3000];
        p.read(&[0, 1], 30_000..33_000, &mut x).unwrap();
        x
    };
    let a = read(&first);
    cx.update(|cx| store.update(cx, |s, cx| s.set_workspace(crate::navigation::route::Workspace::Pipeline, cx)));
    cx.run_until_parked();
    let node: dspk_pipeline::Node =
        serde_json::from_value(serde_json::json!({"op": "scale", "alpha": 3.0, "beta": 0.0})).unwrap();
    cx.update(|cx| {
        store.update(cx, |s, cx| {
            s.execute(
                SessionCommand::AddNode {
                    kind: NodeKind::Op { enabled: true, node },
                    x: 0.0,
                    y: 0.0,
                    id: Some("triple".into()),
                    after: Some("iir".into()),
                },
                cx,
            )
        })
    })
    .unwrap();
    cx.update(|cx| {
        store.update(cx, |s, cx| s.execute(SessionCommand::Connect { from: "triple".into(), to: view.clone() }, cx))
    })
    .unwrap();
    cx.run_until_parked();
    eprintln!("after the canvas edit: {}", state(cx));
    let p = cx.update(|cx| store.read(cx).preview_of(&view)).expect("a preview after the edit");
    let b = read(&p);
    assert!(
        a.iter().zip(&b).all(|(x, y)| (3.0 * x - y).abs() <= 1e-3 * x.abs().max(1.0)),
        "the preview is the chain with the new op"
    );
    cx.update(|cx| vm.update(cx, |vm, _| vm.shown = None));
    cx.update(|cx| store.update(cx, |s, cx| s.set_workspace(crate::navigation::route::Workspace::Explore, cx)));
    wait_long(cx, window, |cx| cx.update(|cx| vm.read(cx).shown.is_some()));
    let on_disk = std::fs::read_to_string(&doc).unwrap();
    assert!(on_disk.contains("triple"), "the edit is saved in the document");
}

/// The file of the bug report (local only): its EMG source, the report's 4 min 35 s window.
#[gpui_kit::test]
#[ignore = "needs datasets/nwb/myomatrix.nwb.zarr"]
fn ops_preview_on_the_report_file(cx: &mut TestAppContext) {
    let path = std::path::PathBuf::from(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../../../../datasets/nwb/myomatrix.nwb.zarr"
    ));
    ops_on_a_second_source(cx, path, "/acquisition/EMG", 275.0, 15.0);
}

/// A value stepped on kitchen's card lands on the session's node (one undo step).
#[gpui_kit::test]
fn a_node_card_edits_its_parameters(cx: &mut TestAppContext) {
    use dspk_session::command::SessionCommand;
    use dspk_session::graph::NodeKind;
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
    use crate::screens::pipeline::catalog::{Template, catalog};
    let template = catalog()
        .into_iter()
        .flat_map(|c| c.items)
        .map(|i| i.template)
        .find(|t| matches!(t, Template::Op(v) if v["op"] == "notch"))
        .expect("the notch in the catalogue");
    cx.update_window(window, |_, window, cx| {
        let pipeline = app.read(cx).pipeline.clone();
        pipeline.update(cx, |p, cx| p.add(&template, window, cx));
    })
    .unwrap();
    cx.run_until_parked();
    let freq = |cx: &mut TestAppContext| {
        cx.update(|cx| {
            store.read(cx).doc.graph.nodes.iter().find_map(|n| match &n.kind {
                NodeKind::Op { node: dspk_pipeline::Node::Notch { freq, .. }, .. } => Some(*freq),
                _ => None,
            })
        })
        .expect("the notch node")
    };
    let before = freq(cx);
    let canvas = cx.update(|cx| app.read(cx).pipeline.read(cx).workspace().read(cx).canvas().clone());
    cx.update(|cx| canvas.update(cx, |c, cx| c.step_param("notch", "freq", 1.0, cx)));
    cx.run_until_parked();
    assert!(freq(cx) > before, "stepped up: {} → {}", before, freq(cx));
    cx.update(|cx| store.update(cx, |s, cx| s.undo(false, cx)));
    cx.run_until_parked();
    assert_eq!(freq(cx), before, "one undo step");
}

/// Who works shows in the title bar (a guest until someone is picked), and Settings has People
/// after the app's own sections.
#[gpui_kit::test]
fn who_works_shows_in_the_title_bar(cx: &mut TestAppContext) {
    let (window, _, _) = open(cx);
    cx.run_until_parked();
    cx.update_window(window, |_, window, cx| {
        window.render_frame(cx);
        assert!(window.find("title-person").bounds().size.width.as_f32() > 0.0, "the person button is shown");
    })
    .unwrap();
}

/// The Pipeline, as the user found it: the open recording's last output deleted on the canvas
/// must not bring another recording's chain onto it, and an output added again on the canvas is a
/// View, so Processing has its chain again.
#[gpui_kit::test]
fn an_output_deleted_and_added_again_on_the_canvas(cx: &mut TestAppContext) {
    use dspk_session::command::SessionCommand;
    use dspk_session::graph::NodeKind;
    use dspk_session::session::RecordingRef;
    use kitchen_pipeline::ItemId;
    let (window, store, app) = open(cx);
    let rec = |p: &str| RecordingRef { path: p.into(), source: None, channels: None, start_sec: None, end_sec: None };
    cx.update(|cx| {
        let ds = Dataset::generate_synthetic(4, 1_000.0, 2.0);
        store.update(cx, |s, cx| {
            s.install(Recording::new(SourceSet::single(ds), Some("/data/b.bin".into())), cx);
            // Another recording's chain, kept aside, then the open one's
            s.execute(SessionCommand::OpenView { recording: rec("/data/a.bin"), name: None }, cx).unwrap();
            s.execute(SessionCommand::OpenView { recording: rec("/data/b.bin"), name: None }, cx).unwrap();
            s.set_workspace(Workspace::Pipeline, cx);
        })
    });
    cx.run_until_parked();
    cx.update_window(window, |_, window, cx| window.render_frame(cx)).unwrap();
    cx.run_until_parked();
    let doc = cx.update(|cx| app.read(cx).pipeline.read(cx).workspace().read(cx).doc().clone());
    let on_canvas = |cx: &mut TestAppContext| {
        cx.update(|cx| {
            let p = doc.read(cx).pipeline();
            (p.sources.keys().cloned().collect::<Vec<_>>(), p.outputs.keys().cloned().collect::<Vec<_>>())
        })
    };
    assert_eq!(on_canvas(cx), (vec!["s2".to_string()], vec!["view:v2".to_string()]), "the open recording's chain only");
    // Its output deleted: no view, and still only its source on the canvas
    cx.update(|cx| {
        doc.update(cx, |d, cx| {
            d.edit(cx, |g, _| {
                g.remove(&ItemId::Output("view:v2".into()));
                Ok(())
            })
        })
    });
    cx.run_until_parked();
    assert!(cx.update(|cx| store.read(cx).doc.views.iter().all(|v| v.recording.path.as_os_str() != "/data/b.bin")));
    assert_eq!(on_canvas(cx).0, vec!["s2".to_string()], "another recording's chain stays aside");
    assert!(cx.update(|cx| store.read(cx).shown_view().is_none()), "Processing shows no other recording's chain");
    // An output added on the canvas: a View, the active one
    cx.update(|cx| {
        doc.update(cx, |d, cx| {
            d.edit(cx, |g, catalog| g.add_output(&ItemId::Source("s2".into()), 0, catalog).ok_or("no output".into()))
        })
    });
    cx.run_until_parked();
    cx.update(|cx| {
        let s = store.read(cx);
        let active = s.active_view().expect("the new output is the view shown");
        assert_eq!(active.recording.path.as_os_str(), "/data/b.bin");
        let node = s.doc.graph.node(&active.id).unwrap();
        assert!(matches!(node.kind, NodeKind::View { .. }));
        assert!(s.doc.graph.node("v1").is_some(), "a.bin's chain is still there");
    });
    // A canvas edit the session cannot take (a source with no recording) does not stay drawn:
    // the canvas is the session again, so it cannot come back later
    cx.update(|cx| {
        doc.update(cx, |d, cx| {
            d.edit(cx, |g, _| {
                g.pipeline.sources.insert("ghost".into(), kitchen_contract::Type::new("signal"));
                Ok(())
            })
        })
    });
    cx.run_until_parked();
    assert!(!on_canvas(cx).0.contains(&"ghost".to_string()), "drawn again from the session");
    let canvas = cx.update(|cx| doc.read(cx).pipeline().clone());
    let session = cx.update(|cx| {
        let s = store.read(cx);
        let open = s.recording.as_ref().and_then(|r| r.path.clone()).unwrap();
        dspk_session::kitchen::to_pipeline(&dspk_session::graph_scope::split(&s.doc.graph, &open).0)
    });
    assert_eq!(canvas, session, "the canvas shows the session's graph, nothing more");
    // An operation added under a name another recording's chain holds (a.bin's `v1`): it stays
    // on the canvas under its own name, and a.bin's view is untouched
    cx.update(|cx| {
        doc.update(cx, |d, cx| {
            d.edit(cx, |g, _| {
                g.pipeline.nodes.insert("v1".into(), kitchen_contract::Node::new("teager_kaiser"));
                Ok(())
            })
        })
    });
    cx.run_until_parked();
    let nodes = cx.update(|cx| doc.read(cx).pipeline().nodes.keys().cloned().collect::<Vec<_>>());
    assert!(nodes.contains(&"v1_2".to_string()), "still on the canvas, renamed: {nodes:?}");
    cx.update(|cx| {
        let g = &store.read(cx).doc.graph;
        assert!(matches!(g.node("v1").map(|n| &n.kind), Some(NodeKind::View { .. })), "a.bin's view stays");
        assert!(matches!(g.node("v1_2").map(|n| &n.kind), Some(NodeKind::Op { .. })));
    });
}

/// With no recording open every workspace says to open one first (the Code dock is not one), and
/// the Pipeline's canvas holds nothing of the session's chains.
#[gpui_kit::test]
fn without_a_recording_every_workspace_asks_for_one(cx: &mut TestAppContext) {
    use dspk_session::command::SessionCommand;
    use dspk_session::session::RecordingRef;
    let (window, store, app) = open(cx);
    let recording =
        RecordingRef { path: "/data/a.bin".into(), source: None, channels: None, start_sec: None, end_sec: None };
    cx.update(|cx| {
        store.update(cx, |s, cx| s.execute(SessionCommand::OpenView { recording, name: None }, cx).unwrap())
    });
    for w in Workspace::ALL.into_iter().filter(|w| w.planned().is_none()) {
        cx.update(|cx| store.update(cx, |s, cx| s.set_workspace(w, cx)));
        cx.run_until_parked();
        cx.update_window(window, |_, window, cx| {
            window.render_frame(cx);
            assert!(window.try_find("start-screen").is_some(), "{w:?} asks for a recording");
        })
        .unwrap();
    }
    let doc = cx.update(|cx| app.read(cx).pipeline.read(cx).workspace().read(cx).doc().clone());
    let p = cx.update(|cx| doc.read(cx).pipeline().clone());
    assert!(p.sources.is_empty() && p.nodes.is_empty() && p.outputs.is_empty(), "{p:?}");
}

/// Opening a recording makes its project's `.dspk/`: the session (`.dspk/session.json`) and the
/// recording's cache (`.dspk/cache/<file>/`), beside the data.
#[gpui_kit::test]
fn opening_a_recording_makes_its_dspk_folder(cx: &mut TestAppContext) {
    test_formats();
    let dir = test_dir("dot-dspk");
    let path = dir.join("rec.twosource");
    std::fs::write(&path, b"").unwrap();
    let (window, store, _app) = open(cx);
    cx.update(|cx| store.update(cx, |s, cx| s.open(path.clone(), cx)));
    wait_long(cx, window, |cx| cx.update(|cx| store.read(cx).recording.is_some()));
    let doc = cx.update(|cx| store.read(cx).document_file().map(std::path::Path::to_path_buf));
    assert_eq!(doc, Some(dir.join(".dspk/session.json")), "the project's session");
    // The session is saved once it stays unchanged for a while
    let dspk = dir.join(".dspk");
    wait_long(cx, window, |cx| {
        cx.executor().advance_clock(crate::data::writer::QUIET);
        dspk.join("session.json").exists() && dspk.join("cache").join("rec.twosource").exists()
    });
}

/// Settings turns the side panels written as scripts on and off while the app runs: their entries
/// come with them and go, and off leaves the frame as it was.
#[gpui_kit::test]
fn script_panels_come_and_go_with_the_setting(cx: &mut TestAppContext) {
    let (window, store, app) = open(cx);
    let has = |cx: &mut TestAppContext| {
        cx.update(|cx| app.read(cx).registry.all().iter().any(|c| c.id.as_ref() == "panel.units"))
    };
    assert!(!has(cx), "off until asked");
    let set = |cx: &mut TestAppContext, on: bool| {
        cx.update(|cx| store.update(cx, |s, cx| s.set_script_panels(on, cx)));
    };
    set(cx, true);
    wait_until(cx, window, has);
    set(cx, false);
    wait_until(cx, window, |cx| !has(cx));
}
