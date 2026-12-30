//! Runs of a core on the CPU: an operation, a pipeline, a session's views written, a recording
//! converted.

use std::collections::BTreeMap;
use std::path::Path;

use kitchen_client::{Answer, Request, RunState, Runtime as _, RuntimeError, Source, Target};
use kitchen_contract::{Edge, Endpoint, Format, Pipeline, RunRecord, RunStatus, Type};
use serde_json::{Value, json};

use crate::Core;
use crate::session::KIND;
use crate::tests::{Folder, ana};

/// The record of `run`, once it ended.
fn ended(core: &Core, run: &str) -> RunRecord {
    let watched = kitchen_client::Watched { runs: vec![run.into()], ..Default::default() };
    let events = core.local().subscribe(&ana(), watched).unwrap();
    while let Some(event) = events.recv() {
        if let kitchen_client::Change::Run { state: RunState::Ended { record }, .. } = event.change {
            return *record;
        }
    }
    panic!("nobody told how {run} ended")
}

/// Starts the app's own call `method` as a client; the run's record.
pub(crate) fn called(core: &Core, method: &str, body: Value) -> Result<RunRecord, String> {
    let request = Request::AppCall { method: method.into(), body };
    match core.local().call_from_client(&ana(), request).map_err(|e| e.to_string())? {
        Answer::AppAnswer { body } => Ok(ended(core, body["run"].as_str().unwrap())),
        other => panic!("{other:?}"),
    }
}

fn samples(core: &Core, path: &Path) -> Vec<f32> {
    let recording = core.recordings().stored(path, "").unwrap();
    let mut values = vec![0.0; 2000];
    recording.read(&[0, 1], 0..1000, &mut values).unwrap();
    values
}

fn on_the_recording(core: &Core, target: Target, source: &str) -> RunRecord {
    let recording =
        Source::Path { path: core.folder().join("day/rec.bin"), ty: Type::new("signal"), format: Format("raw".into()) };
    let fillings = vec![BTreeMap::from([(source.to_string(), recording)])];
    let options = BTreeMap::from([("device".to_string(), json!("cpu"))]);
    match core.local().call(&ana(), Request::Run { target, fillings, options }).unwrap() {
        Answer::Started { runs, .. } => ended(core, &runs[0]),
        other => panic!("{other:?}"),
    }
}

#[test]
fn an_operation_and_a_pipeline_run_on_a_recording() {
    let folder = Folder::new("run");
    let core = Core::new(&folder.0, Vec::new()).unwrap();
    let stored = samples(&core, &folder.0.join("day/rec.bin"));
    let squared: Vec<f32> = stored.iter().map(|v| v * v).collect();
    let near = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(a, b)| (a - b).abs() <= 1e-3 * b.abs().max(1.0));

    let target = Target::Op { op: "square".into(), params: BTreeMap::new() };
    let record = on_the_recording(&core, target, "signal");
    assert_eq!(record.status, RunStatus::Succeeded, "{record:?}");
    let made = core.local().store().result(&record.outputs["signal"]).unwrap();
    assert!(near(&samples(&core, &made.path), &squared));

    let node = |op: &str| serde_json::from_value(json!({ "op": op })).unwrap();
    let pipeline = Pipeline {
        version: kitchen_contract::PIPELINE_VERSION,
        app: "dspk".into(),
        sources: [("rec".to_string(), Type::new("signal"))].into(),
        nodes: [("sq".to_string(), node("square")), ("root".to_string(), node("sqrt"))].into(),
        edges: vec![
            Edge(Endpoint::source("rec"), Endpoint::port("sq", "signal")),
            Edge(Endpoint::port("sq", "signal"), Endpoint::port("root", "signal")),
        ],
        outputs: [
            ("a".to_string(), Endpoint::port("sq", "signal")),
            ("b".to_string(), Endpoint::port("root", "signal")),
        ]
        .into(),
        layout: Default::default(),
    };
    let record = on_the_recording(&core, Target::Pipeline { pipeline }, "rec");
    assert_eq!(record.status, RunStatus::Succeeded, "{record:?}");
    let of = |name: &str| samples(&core, &core.local().store().result(&record.outputs[name]).unwrap().path);
    let sizes: Vec<f32> = stored.iter().map(|v| v.abs()).collect();
    assert!(near(&of("a"), &squared) && near(&of("b"), &sizes));
}

#[test]
fn a_view_is_written_beside_the_recording_and_events_join_the_session() {
    let folder = Folder::new("write");
    let core = Core::new(&folder.0, Vec::new()).unwrap();
    let raw = std::fs::read(folder.0.join("day/rec.bin")).unwrap();
    let doc = core.local().open_doc(&ana(), KIND, "day").unwrap().info.doc;
    let write = |more: Value| {
        let mut body = json!({ "doc": doc, "device": "cpu" });
        body.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
        called(&core, "session.write", body)
    };
    assert!(write(json!({})).unwrap_err().contains("no view yet"));
    let open = json!({ "command": "open_view", "recording": { "path": "day/rec.bin" } });
    core.local().apply_edits(&ana(), &doc, vec![open], None).unwrap();
    assert!(write(json!({})).unwrap_err().contains("no enabled steps"));

    let step = |view: &str, op: &str, params: Value| json!({ "command": "add_step", "view": view, "op": op, "params": params });
    core.local().apply_edits(&ana(), &doc, vec![step("v1", "square", json!({}))], None).unwrap();
    let record = write(json!({})).unwrap();
    assert_eq!(record.status, RunStatus::Succeeded, "{record:?}");
    let path = "day/results/rec.v1.processed.zarr";
    assert_eq!(record.metrics["written"], json!([{ "output": "v1", "path": path, "kind": "processed" }]));
    assert_eq!(samples(&core, &folder.0.join(path))[3], 9.0);
    assert!(write(json!({})).unwrap_err().contains("`replace`"));
    assert_eq!(write(json!({ "replace": true })).unwrap().status, RunStatus::Succeeded);
    assert!(write(json!({ "to": "day/rec.bin" })).unwrap_err().contains(".zarr"));
    // Somebody's own recording is written over by nobody, the app included
    let theirs = folder.0.join("day/theirs.zarr");
    std::fs::create_dir(&theirs).unwrap();
    let body = json!({ "doc": doc, "device": "cpu", "to": theirs, "replace": true });
    let over = Request::AppCall { method: "session.write".into(), body };
    let refused = core.local().call(&ana(), over).unwrap_err();
    assert!(matches!(&refused, RuntimeError::Forbidden(why) if why.contains("not written by dspk")), "{refused:?}");

    // The events of a second view of the recording
    let copy = json!({ "command": "copy_view", "view": "v1", "name": "large" });
    core.local()
        .apply_edits(&ana(), &doc, vec![copy, step("v2", "crossings", json!({ "level": 100.5 }))], None)
        .unwrap();
    let record = write(json!({ "outputs": ["v2"] })).unwrap();
    assert_eq!(record.status, RunStatus::Succeeded, "{record:?}");
    let body = core.local().get_doc(&ana(), &doc).unwrap().body;
    assert_eq!(body["event_sets"][0]["name"], "large", "{body}");
    assert_eq!(std::fs::read(folder.0.join("day/rec.bin")).unwrap(), raw, "the recording is only read");
}

#[test]
fn a_recording_is_converted_once() {
    let folder = Folder::new("convert");
    let core = Core::new(&folder.0, Vec::new()).unwrap();
    // Two channels of 16-bit samples
    let stored: Vec<u8> = (0..2000i16).flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(folder.0.join("day/probe.bin"), &stored).unwrap();
    let about = r#"{"channels": 2, "sample_rate_hz": 1000, "format": "int16", "order": "time_major", "gain": 0.195}"#;
    std::fs::write(folder.0.join("day/probe.meta"), about).unwrap();
    let convert = |body: Value| called(&core, "recording.convert", body);
    let record = convert(json!({ "recording": "day/probe.bin" })).unwrap();
    assert_eq!(record.status, RunStatus::Succeeded, "{record:?}");
    assert_eq!(record.metrics["path"], "day/probe.nwb.zarr");
    let converted = folder.0.join("day/probe.nwb.zarr");
    assert!(converted.is_dir() && dspk_session::results::made_by_dspk(&converted), "listed in its project");
    assert_eq!(std::fs::read(folder.0.join("day/probe.bin")).unwrap(), stored, "the original stays");
    assert!(convert(json!({ "recording": "day/probe.bin" })).unwrap_err().contains("is there"));
    assert!(convert(json!({ "recording": "day/probe.bin", "to": "x.zarr" })).unwrap_err().contains(".nwb.zarr"));
    assert!(convert(json!({ "recording": "../rec.bin" })).is_err());
}
