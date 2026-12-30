//! The open project's session and runs, shared with whoever else works in its core.

use std::path::{Path, PathBuf};

use super::extended::test_formats;
use super::*;
use crate::data::core::{self, Runtime as _};
use crate::data::store::NodeRun;
use dspk_session::command::SessionCommand;
use dspk_session::epoch::EpochDoc;
use dspk_session::graph::NodeKind;
use kitchen_client::{Answer, Caller, Request};
use serde_json::{Value, json};

/// The app with a raw recording of 4 channels open, in the project `name`.
fn project(cx: &mut TestAppContext, name: &str) -> (AnyWindowHandle, Entity<Store>, PathBuf) {
    test_formats();
    let path = test_dir(name).join("rec.bin");
    let samples: Vec<u8> = (0..4 * 6000).flat_map(|i| ((i % 977) as i16 - 400).to_le_bytes()).collect();
    std::fs::write(&path, samples).unwrap();
    let about = r#"{"channels": 4, "sample_rate_hz": 30000, "format": "int16", "order": "time_major", "gain": 0.195}"#;
    std::fs::write(path.with_extension("meta"), about).unwrap();
    let (window, store, _app) = open(cx);
    cx.update(|cx| store.update(cx, |s, cx| s.open(path.clone(), cx)));
    wait_long(cx, window, |cx| cx.update(|cx| store.read(cx).in_core() && store.read(cx).active_view().is_some()));
    (window, store, path)
}

fn agent() -> Caller {
    Caller::new("Ana", "mcp")
}

/// An edit of the session by an agent.
fn agents_edit(cx: &mut TestAppContext, store: &Entity<Store>, path: &Path, edit: Value) {
    let doc = cx.update(|cx| store.read(cx).session_id().unwrap().to_string());
    let core = core::of(&core::folder_of(path)).unwrap();
    core.local().apply_edits(&agent(), &doc, vec![edit], None).unwrap();
}

fn epoch(path: &Path, name: &str) -> EpochDoc {
    EpochDoc {
        id: String::new(),
        recording: path.to_path_buf(),
        name: name.into(),
        kind: "epoch".into(),
        start_sec: 0.0,
        end_sec: 0.1,
        notes: String::new(),
    }
}

fn add_epoch(cx: &mut TestAppContext, store: &Entity<Store>, path: &Path, name: &str) {
    let command = SessionCommand::SetEpochs { epochs: vec![epoch(path, name)] };
    cx.update(|cx| store.update(cx, |s, cx| s.execute(command, cx))).unwrap();
}

fn epochs(cx: &mut TestAppContext, store: &Entity<Store>) -> Vec<String> {
    cx.update(|cx| store.read(cx).doc.epochs.iter().map(|e| e.name.clone()).collect())
}

/// Lets the session be saved.
fn quiet(cx: &mut TestAppContext) {
    cx.run_until_parked();
    cx.executor().advance_clock(crate::data::writer::QUIET * 2);
    cx.run_until_parked();
}

/// The app and an agent edit one session: each sees the other's edits, undo takes the last one back
/// whoever made it, and all of it is saved.
#[gpui_kit::test]
fn an_agents_edits_show_and_the_apps_reach_it(cx: &mut TestAppContext) {
    let (window, store, path) = project(cx, "shared-session");
    add_epoch(cx, &store, &path, "mine");
    assert_eq!(epochs(cx, &store), ["mine"], "shown before the core has it");
    cx.run_until_parked();
    let edit = json!({ "command": "set_epochs", "epochs": [epoch(&path, "theirs")] });
    agents_edit(cx, &store, &path, edit);
    wait_until(cx, window, |cx| epochs(cx, &store) == ["mine", "theirs"]);

    // An edit made before the other's was heard of is made again on it
    let edit = json!({ "command": "set_epochs", "epochs": [epoch(&path, "third")] });
    agents_edit(cx, &store, &path, edit);
    cx.update(|cx| store.update(cx, |s, cx| s.execute(SessionCommand::RemoveEpoch { id: first(s) }, cx))).unwrap();
    wait_until(cx, window, |cx| epochs(cx, &store) == ["theirs", "third"]);

    let undo = |cx: &mut TestAppContext, redo| {
        cx.update(|cx| store.update(cx, |s, cx| s.undo(redo, cx)));
        cx.run_until_parked();
    };
    undo(cx, false);
    undo(cx, false);
    assert_eq!(epochs(cx, &store), ["mine", "theirs"], "the agent's was taken back too");
    undo(cx, true);
    assert_eq!(epochs(cx, &store), ["mine", "theirs", "third"]);
    quiet(cx);
    let file = path.with_file_name(".dspk").join("session.json");
    assert!(std::fs::read_to_string(file).unwrap().contains("theirs"));
}

fn first(s: &Store) -> String {
    s.doc.epochs[0].id.clone()
}

/// A session file something else wrote is not overwritten: the user is asked, and may go on from it.
#[gpui_kit::test]
fn a_session_changed_outside_is_not_overwritten(cx: &mut TestAppContext) {
    let (_window, store, path) = project(cx, "session-conflict");
    quiet(cx);
    let file = path.with_file_name(".dspk").join("session.json");
    let mut outside: Value = serde_json::from_str(&std::fs::read_to_string(&file).unwrap()).unwrap();
    outside["epochs"] = json!([epoch(&path, "outside")]);
    outside["epochs"][0]["id"] = json!("e9");
    std::fs::write(&file, outside.to_string()).unwrap();
    add_epoch(cx, &store, &path, "mine");
    quiet(cx);
    assert!(cx.update(|cx| store.read(cx).session_conflict().is_some()));
    assert!(!std::fs::read_to_string(&file).unwrap().contains("mine"));
    let asked = cx.update(|cx| kitchen_shell::closing::unsaved(cx).len());
    assert_eq!(asked, 1, "closing the app asks about it");
    cx.update(|cx| store.update(cx, |s, cx| s.discard_session(cx)));
    cx.run_until_parked();
    assert_eq!(epochs(cx, &store), ["outside"]);
    assert!(cx.update(|cx| store.read(cx).session_conflict().is_none()));
}

/// Another project and back: each keeps its own session, and what was done last is not lost.
#[gpui_kit::test]
fn leaving_a_project_saves_it_and_coming_back_finds_it(cx: &mut TestAppContext) {
    let (window, store, path) = project(cx, "left-project");
    let other = test_dir("other-project").join("rec.bin");
    for from in [path.clone(), path.with_extension("meta")] {
        std::fs::copy(&from, other.with_file_name(from.file_name().unwrap())).unwrap();
    }
    add_epoch(cx, &store, &path, "mine");
    let go = |cx: &mut TestAppContext, to: &Path| {
        cx.update(|cx| store.update(cx, |s, cx| s.open(to.to_path_buf(), cx)));
        wait_long(cx, window, |cx| {
            cx.update(|cx| store.read(cx).active_view().is_some_and(|v| v.recording.path == to))
        });
    };
    go(cx, &other);
    assert!(epochs(cx, &store).is_empty(), "the other project's");
    let file = path.with_file_name(".dspk").join("session.json");
    assert!(std::fs::read_to_string(&file).unwrap().contains("mine"));
    go(cx, &path);
    assert_eq!(epochs(cx, &store), ["mine"]);
}

/// A write is a run of the core, and one an agent starts shows as the app's job: its nodes, its
/// label, its end.
#[gpui_kit::test]
fn writes_are_runs_also_an_agents(cx: &mut TestAppContext) {
    let (window, store, path) = project(cx, "write-runs");
    let view = cx.update(|cx| store.read(cx).active_view().unwrap().id.clone());
    let node = serde_json::from_value(json!({"op": "scale", "alpha": 2.0, "beta": 0.0})).unwrap();
    let id = Some("double".to_string());
    for command in [
        SessionCommand::AddOp { view, node, index: None, id: id.clone() },
        SessionCommand::AddNode { kind: NodeKind::Write {}, x: 0.0, y: 0.0, id: Some("out".into()), after: id },
    ] {
        cx.update(|cx| store.update(cx, |s, cx| s.execute(command, cx))).unwrap();
    }
    assert!(cx.update(|cx| store.read(cx).runs_in_core(&path)));
    let ids = ["out".to_string()];
    let writing = cx.update(|cx| store.update(cx, |s, cx| s.write_outputs(&ids, cx)));
    assert_eq!(writing, ids);
    wait_long(cx, window, |cx| cx.update(|cx| store.read(cx).job.is_none()));
    let done = |cx: &mut TestAppContext| {
        cx.update(|cx| {
            let s = store.read(cx);
            assert_eq!(s.last_failed, None);
            matches!(s.node_status.get("out"), Some(NodeRun::Done { .. }))
        })
    };
    assert!(done(cx));
    let output = crate::data::jobs::processed_path(&path, "out");
    let written = crate::sources::open(&output, None).unwrap();
    assert_eq!((written.info().channels.len(), written.info().samples), (4, 6000));

    let labels = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
    let _sub = cx.update(|cx| {
        store.update(cx, |s, _| s.node_status.clear());
        let labels = labels.clone();
        cx.subscribe(&store, move |store, _: &crate::data::store::AppEvent, cx| {
            labels.borrow_mut().extend(store.read(cx).job.as_ref().map(|job| job.label.clone()));
        })
    });
    let doc = cx.update(|cx| store.read(cx).session_id().unwrap().to_string());
    let body = json!({ "doc": doc, "outputs": ["out"], "replace": true });
    let request = Request::AppCall { method: "session.write".into(), body };
    let core = core::of(&core::folder_of(&path)).unwrap();
    assert!(matches!(core.local().call(&agent(), request), Ok(Answer::AppAnswer { .. })));
    wait_long(cx, window, done);
    let label = labels.borrow().first().cloned().unwrap_or_default();
    assert!(label.contains("out") && label.contains("mcp"), "{label}");
}

/// What the core will not start is a job that failed, and the next may start.
#[gpui_kit::test]
fn a_run_the_core_refuses_says_why(cx: &mut TestAppContext) {
    let (window, store, _path) = project(cx, "refused-run");
    let start = crate::data::store::RunStart {
        method: "recording.convert",
        body: json!({ "recording": "gone.bin" }),
        doing: "Converting".into(),
        made: "/path",
    };
    let started = cx.update(|cx| store.update(cx, |s, cx| s.start_run_on([], "Convert", start, |_, _, _| {}, cx)));
    assert!(started);
    wait_until(cx, window, |cx| cx.update(|cx| store.read(cx).job.is_none()));
    let failed = cx.update(|cx| store.read(cx).last_failed.clone()).expect("why");
    assert_eq!(failed.0, "Convert");
}
