//! What the store does behind the views: the playhead's events, previews that wait for one fit,
//! and the outputs written.

use std::cell::Cell;
use std::rc::Rc;

use super::extended::test_formats;
use super::*;
use crate::data::store::AppEvent;
use dspk_session::command::SessionCommand;
use dspk_session::graph::NodeKind;
use dspk_session::session::RecordingRef;

fn op(json: serde_json::Value) -> dspk_pipeline::Node {
    serde_json::from_value(json).unwrap()
}

fn run(cx: &mut TestAppContext, store: &Entity<Store>, command: SessionCommand) {
    cx.update(|cx| store.update(cx, |s, cx| s.execute(command, cx))).unwrap();
}

/// The window moved is what the views redraw for: a playhead that moves inside it says only so.
#[gpui_kit::test]
fn the_playhead_moves_the_window_only_when_it_leaves(cx: &mut TestAppContext) {
    let (_window, store, _app) = open(cx);
    install(cx, &store);
    let (moved, played) = (Rc::new(Cell::new(0)), Rc::new(Cell::new(0)));
    let _sub = cx.update(|cx| {
        let (moved, played) = (moved.clone(), played.clone());
        cx.subscribe(&store, move |_, e: &AppEvent, _| match e {
            AppEvent::WindowMoved => moved.set(moved.get() + 1),
            AppEvent::PlaybackChanged => played.set(played.get() + 1),
            _ => {}
        })
    });
    // The window is at the start already and stays there
    for t in [0.01, 0.02, 0.0] {
        cx.update(|cx| store.update(cx, |s, cx| s.scrub_to(t, cx)));
        cx.run_until_parked();
    }
    assert_eq!((moved.get(), played.get()), (0, 3));
    cx.update(|cx| store.update(cx, |s, cx| s.scrub_to(5.0, cx)));
    cx.run_until_parked();
    assert_eq!((moved.get(), played.get()), (1, 4));
}

/// Two views with the same chain wait for the same whitening fit: both are previewed after it.
#[gpui_kit::test]
fn views_sharing_a_whitening_fit_are_all_previewed(cx: &mut TestAppContext) {
    let (window, store, _app) = open(cx);
    cx.update(|cx| {
        let ds = Dataset::generate_synthetic(6, 10_000.0, 4.0);
        store.update(cx, |s, cx| {
            s.install(Recording::new(SourceSet::single(ds), Some("/nonexistent/shared-whiten.zarr".into())), cx)
        });
    });
    cx.run_until_parked();
    let source = cx.update(|cx| store.read(cx).sources().unwrap().default_entry().id.clone());
    let first = cx.update(|cx| store.update(cx, |s, cx| s.view_for_source(&source, cx))).expect("a view");
    let recording = cx.update(|cx| store.read(cx).doc.view(&first).unwrap().recording.clone());
    let whiten = |cx: &mut TestAppContext, view: &str| {
        let node = op(serde_json::json!({"op": "whiten"}));
        run(cx, &store, SessionCommand::AddOp { view: view.into(), node, index: None, id: None });
    };
    // The first gets its op before the second opens: a view with no work closes when another is
    // shown. Both ask before the fit, which runs in the background, is back.
    whiten(cx, &first);
    run(cx, &store, SessionCommand::OpenView { recording, name: Some("Second".into()) });
    let second = cx.update(|cx| store.read(cx).doc.active_view.clone()).expect("the view opened");
    assert_ne!(first, second);
    whiten(cx, &second);
    wait_long(cx, window, |cx| {
        cx.update(|cx| [&first, &second].iter().all(|v| store.read(cx).preview_of(v).is_some()))
    });
}

/// Every Write asked for is written, over the part of the recording its source names: the two
/// outputs of one source in one read, then the one of another source.
#[gpui_kit::test]
fn every_output_is_written_over_its_sources_part(cx: &mut TestAppContext) {
    test_formats();
    let path = test_dir("outputs").join("outputs.twosource");
    std::fs::write(&path, b"").unwrap();
    let (window, store, _app) = open(cx);
    cx.update(|cx| store.update(cx, |s, cx| s.open(path.clone(), cx)));
    wait_long(cx, window, |cx| cx.update(|cx| store.read(cx).recording.is_some()));
    let part = |start: f64, end: f64| NodeKind::Source {
        recording: RecordingRef {
            path: path.clone(),
            source: Some("emg".into()),
            channels: None,
            start_sec: Some(start),
            end_sec: Some(end),
        },
    };
    let scale = |alpha: f64| NodeKind::Op {
        enabled: true,
        node: op(serde_json::json!({"op": "scale", "alpha": alpha, "beta": 0.0})),
    };
    for (id, kind, after) in [
        ("early", part(1.0, 3.5), None),
        ("double", scale(2.0), Some("early")),
        ("out_a", NodeKind::Write {}, Some("double")),
        ("triple", scale(3.0), Some("early")),
        ("out_b", NodeKind::Write {}, Some("triple")),
        ("late", part(10.0, 11.0), None),
        ("half", scale(0.5), Some("late")),
        ("out_c", NodeKind::Write {}, Some("half")),
    ] {
        let after = after.map(str::to_string);
        run(cx, &store, SessionCommand::AddNode { kind, x: 0.0, y: 0.0, id: Some(id.into()), after });
    }
    let ids: Vec<String> = ["out_a", "out_b", "out_c"].map(String::from).to_vec();
    let writing = cx.update(|cx| store.update(cx, |s, cx| s.write_outputs(&ids, cx)));
    assert_eq!(writing, ids);
    wait_long(cx, window, |cx| cx.update(|cx| store.read(cx).job.is_none()));
    cx.update(|cx| assert!(store.read(cx).last_failed.is_none(), "{}", store.read(cx).status));
    for (id, samples) in [("out_a", 25_000), ("out_b", 25_000), ("out_c", 10_000)] {
        let output = crate::data::jobs::processed_path(&path, id);
        let written = crate::sources::open(&output, None).unwrap_or_else(|e| panic!("{}: {e}", output.display()));
        assert_eq!((written.info().channels.len(), written.info().samples), (2, samples), "{id}");
    }
}
