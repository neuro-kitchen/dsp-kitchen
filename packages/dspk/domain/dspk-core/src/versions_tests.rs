//! A project whose step's operation got a newer version (`test_gain`: version 1 multiplies by the
//! gain, version 2 by its square), through the core as an agent has it:
//!
//! ```text
//! cargo test -p dspk-core --features test-ops --lib versions
//! ```

use std::path::PathBuf;

use kitchen_client::{Answer, Cancel, Processing, Reach, Request, Runtime as _, SourceView};
use kitchen_contract::RunStatus;
use serde_json::{Value, json};

use crate::runs_tests::called;
use crate::session::KIND;
use crate::tests::{Folder, ana};
use crate::{Comparison, Core};

const DAY: &str = "day";

/// A project made when the operation had one version: its step says none.
fn old_project(name: &str) -> (Folder, Core, String) {
    let folder = Folder::new(name);
    let session = json!({ "dspk_session": 1, "views": [{ "id": "v1", "name": "rec",
        "recording": { "path": folder.0.join("day/rec.bin") },
        "ops": [{ "id": "gain", "node": { "op": "test_gain", "gain": 3.0 } }] }] });
    let file = session_file(&folder);
    std::fs::create_dir_all(file.parent().unwrap()).unwrap();
    std::fs::write(file, session.to_string()).unwrap();
    let core = Core::new(&folder.0, Vec::new()).unwrap();
    let doc = core.local().open_doc(&ana(), KIND, DAY).unwrap().info.doc;
    (folder, core, doc)
}

fn session_file(folder: &Folder) -> PathBuf {
    folder.0.join("day/.dspk/session.json")
}

fn asked(core: &Core, method: &str, body: Value) -> Value {
    match core.local().call_from_client(&ana(), Request::AppCall { method: method.into(), body }).unwrap() {
        Answer::AppAnswer { body } => body,
        other => panic!("{other:?}"),
    }
}

/// Samples 10 and 11 of channel 0 (which counts up from 0) through the step of `view` as it is now.
fn seen(core: &Core, doc: &str) -> Vec<f32> {
    let body = core.local().get_doc(&ana(), doc).unwrap().body;
    let node = body["views"][0]["ops"][0]["node"].clone();
    let view = SourceView {
        path: "day/rec.bin".into(),
        rows: vec![0],
        start: 10,
        end: 12,
        width: 10,
        processing: Some(Processing { rows: vec![0, 1], nodes: vec![node] }),
        ..Default::default()
    };
    core.local().view_source(&ana(), view, &Cancel::default()).unwrap().values
}

#[test]
fn an_old_project_keeps_its_numbers_until_the_newer_version_is_taken() {
    let (folder, core, doc) = old_project("versions_kept");
    assert_eq!(seen(&core, &doc), [30.0, 33.0], "as before the change");
    let updates = asked(&core, "session.updates", json!({ "doc": doc }));
    let update = &updates["updates"][0];
    assert_eq!((&update["step"], &update["pinned"], &update["newest"]), (&json!("gain"), &json!(1), &json!(2)));
    assert!(update["changed"].as_str().unwrap().contains("squared"), "{update}");

    // What is written keeps it too, and says so
    let record = called(&core, "session.write", json!({ "doc": doc, "device": "cpu" })).unwrap();
    assert_eq!(record.status, RunStatus::Succeeded, "{record:?}");
    let written = folder.0.join("day/results/rec.v1.processed.zarr");
    let of = |core: &Core| {
        let mut values = [0.0; 2];
        core.recordings().stored(&written, "").unwrap().read(&[0], 10..12, &mut values).unwrap();
        values
    };
    assert_eq!(of(&core), [30.0, 33.0]);
    let beside = format!("{}{}", written.display(), dspk_pipeline::PROVENANCE_SUFFIX);
    assert!(std::fs::read_to_string(beside).unwrap().contains("\"version\": 1"));

    let take = json!({ "command": "take_version", "step": "gain" });
    core.documents().apply_by(&ana(), Reach::Clients, &doc, vec![take], None).unwrap();
    assert_eq!(seen(&core, &doc), [90.0, 99.0], "no tile of the old one is shown");
    assert_eq!(asked(&core, "session.updates", json!({ "doc": doc }))["updates"], json!([]));
    called(&core, "session.write", json!({ "doc": doc, "device": "cpu", "replace": true })).unwrap();
    assert_eq!(of(&core), [90.0, 99.0]);

    // It is an edit as any other: undone, the numbers are back
    core.local().undo_doc(&ana(), &doc).unwrap();
    assert_eq!(seen(&core, &doc), [30.0, 33.0]);
}

#[test]
fn a_version_is_compared_on_a_part_of_the_recording() {
    let (_folder, core, doc) = old_project("versions_compared");
    let compare = |more: Value| {
        let mut body = json!({ "doc": doc, "step": "gain", "device": "cpu" });
        body.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
        called(&core, "session.compare_version", body)
    };
    let record = compare(json!({ "start_sec": 0.1, "end_sec": 0.2, "channels": [1], "width": 4 })).unwrap();
    assert_eq!(record.status, RunStatus::Succeeded, "{record:?}");
    let found: Comparison = serde_json::from_value(serde_json::to_value(&record.metrics).unwrap()).unwrap();
    assert_eq!((found.pinned, found.other, found.start_sec, found.end_sec), (1, 2, 0.1, 0.2));
    // Channel 1 is 0, -1, -2, …: 3 times it, and 9 times it
    let difference = &found.difference;
    let at = difference.largest_at.as_ref().unwrap();
    assert_eq!((difference.largest, at.channel, at.sec), (6.0 * 199.0, 1, 0.199));
    assert!((difference.relative.unwrap() - 2.0).abs() < 1e-9, "{difference:?}");
    assert_eq!((found.channels.len(), found.channels[0].channel), (1, 1));
    assert_eq!(found.channels[0].pinned[0], Some([-3.0 * 124.0, -300.0]));
    assert_eq!(found.channels[0].difference[3], Some([-6.0 * 199.0, -6.0 * 175.0]));

    // Every channel, where nothing was said; the session is as it was
    let record = compare(json!({})).unwrap();
    assert_eq!(record.metrics["channels"].as_array().unwrap().len(), 2);
    assert_eq!(seen(&core, &doc), [30.0, 33.0]);
    for (what, wrong) in [
        ("the version it has", json!({ "version": 1 })),
        ("a version there is not", json!({ "version": 9 })),
        ("another channel", json!({ "channels": [5] })),
        ("after the end", json!({ "start_sec": 50.0 })),
    ] {
        assert!(compare(wrong).is_err(), "{what}");
    }
}

#[test]
fn a_session_of_a_newer_dspk_is_refused_and_left_as_it_is() {
    let folder = Folder::new("versions_newer");
    let file = session_file(&folder);
    std::fs::create_dir_all(file.parent().unwrap()).unwrap();
    std::fs::write(&file, r#"{"dspk_session": 2, "scenes": []}"#).unwrap();
    let core = Core::new(&folder.0, Vec::new()).unwrap();
    let refused = core.local().open_doc(&ana(), KIND, DAY).unwrap_err().to_string();
    assert!(refused.contains("update dspk"), "{refused}");
    assert_eq!(std::fs::read_to_string(&file).unwrap(), r#"{"dspk_session": 2, "scenes": []}"#);
}
