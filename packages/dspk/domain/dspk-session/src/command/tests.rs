use super::*;
use crate::graph::NodeKind;
use crate::session::Show;
use dspk_pipeline::{Band, Design, Mode, Start};

fn bandpass(lo: f64, hi: f64) -> Node {
    Node::Iir {
        band: Band::Bandpass,
        cutoff: vec![lo, hi],
        order: 3,
        design: Design::Butterworth,
        ripple_db: None,
        mode: Mode::ForwardBackward,
        start: Start::Rest,
    }
}

fn opened() -> SessionDoc {
    let mut d = SessionDoc::default();
    let rec =
        RecordingRef { path: "/data/rec.bin".into(), source: None, channels: None, start_sec: None, end_sec: None };
    assert_eq!(apply(&mut d, SessionCommand::OpenView { recording: rec, name: None }), Ok(Changed::Views));
    d
}

#[test]
fn test_open_add_set_remove() {
    let mut d = opened();
    assert_eq!(d.active().unwrap().name, "rec.bin");
    apply(&mut d, SessionCommand::AddOp { view: "v1".into(), node: bandpass(300.0, 6000.0), index: None, id: None })
        .unwrap();
    apply(&mut d, SessionCommand::AddOp { view: "v1".into(), node: Node::Cmr {}, index: None, id: None }).unwrap();
    assert_eq!(d.views[0].ops.iter().map(|o| o.id.as_str()).collect::<Vec<_>>(), ["iir", "cmr"]);
    apply(&mut d, SessionCommand::SetOp { view: "v1".into(), op: "iir".into(), node: bandpass(500.0, 5000.0) })
        .unwrap();
    assert_eq!(d.views[0].ops[0].node, bandpass(500.0, 5000.0));
    apply(&mut d, SessionCommand::MoveOp { view: "v1".into(), op: "cmr".into(), index: 0 }).unwrap();
    assert_eq!(d.views[0].ops[0].id, "cmr");
    apply(&mut d, SessionCommand::RemoveOp { view: "v1".into(), op: "cmr".into() }).unwrap();
    assert_eq!(d.views[0].ops.len(), 1);
}

/// Views are named by their source (the file for a file of one source).
#[test]
fn test_views_are_named_by_source() {
    let mut d = opened();
    let emg = RecordingRef {
        path: "/data/meps.nwb.zarr".into(),
        source: Some("/acquisition/EMG".into()),
        channels: None,
        start_sec: None,
        end_sec: None,
    };
    apply(&mut d, SessionCommand::OpenView { recording: emg, name: None }).unwrap();
    assert_eq!(d.active().unwrap().name, "EMG");
    let main = RecordingRef {
        path: "/data/rec.zarr".into(),
        source: Some(dspk::io::sources::MAIN.into()),
        channels: None,
        start_sec: None,
        end_sec: None,
    };
    assert_eq!(crate::session::view_name(&main), "rec.zarr");
}

#[test]
fn test_invalid_commands_leave_the_document_unchanged() {
    let mut d = opened();
    let before = d.clone();
    let bad_iir = Node::Iir {
        band: Band::Bandpass,
        cutoff: vec![300.0],
        order: 3,
        design: Design::Butterworth,
        ripple_db: None,
        mode: Mode::ForwardBackward,
        start: Start::Rest,
    };
    assert!(apply(&mut d, SessionCommand::AddOp { view: "v1".into(), node: bad_iir, index: None, id: None }).is_err());
    assert!(
        apply(
            &mut d,
            SessionCommand::AddOp { view: "v1".into(), node: Node::Car {}, index: None, id: Some("read".into()) }
        )
        .is_err()
    );
    assert!(apply(&mut d, SessionCommand::RemoveOp { view: "v1".into(), op: "nope".into() }).is_err());
    assert!(apply(&mut d, SessionCommand::SelectView { view: "v9".into() }).is_err());
    let display = DisplayDoc { lanes: 0, ..DisplayDoc::default() };
    assert!(apply(&mut d, SessionCommand::SetDisplay { view: "v1".into(), display }).is_err());
    assert_eq!(d, before);
}

#[test]
fn test_copy_with_a_channel_subset() {
    let mut d = opened();
    apply(&mut d, SessionCommand::AddOp { view: "v1".into(), node: Node::Cmr {}, index: None, id: None }).unwrap();
    apply(&mut d, SessionCommand::CopyView { view: "v1".into(), channels: Some(vec![4, 5]), name: None }).unwrap();
    let copy = d.active().unwrap();
    assert_eq!((copy.id.as_str(), copy.recording.channels.as_deref()), ("v2", Some(&[4, 5][..])));
    let nodes = |ops: &[crate::session::OpDoc]| ops.iter().map(|o| (o.enabled, o.node.clone())).collect::<Vec<_>>();
    assert_eq!(nodes(&copy.ops), nodes(&d.views[0].ops), "the copy starts with the same chain");
    assert_ne!(copy.ops[0].id, d.views[0].ops[0].id, "its own ops: edits to it leave the original alone");
    // A copy of a subset stays inside it
    assert!(
        apply(&mut d, SessionCommand::CopyView { view: "v2".into(), channels: Some(vec![6]), name: None }).is_err()
    );
}

#[test]
fn test_close_moves_the_active_view() {
    let mut d = opened();
    apply(&mut d, SessionCommand::CopyView { view: "v1".into(), channels: None, name: None }).unwrap();
    apply(&mut d, SessionCommand::CloseView { view: "v2".into() }).unwrap();
    assert_eq!(d.active_view.as_deref(), Some("v1"));
    apply(&mut d, SessionCommand::CloseView { view: "v1".into() }).unwrap();
    assert_eq!(d.active_view, None);
}

#[test]
fn test_commands_are_json() {
    let cmd: SessionCommand = serde_json::from_str(
        r#"{"command": "set_op", "view": "v1", "op": "iir", "node": {"op": "iir", "band": "highpass", "cutoff": [250.0]}}"#,
    )
    .unwrap();
    let mut d = opened();
    apply(&mut d, SessionCommand::AddOp { view: "v1".into(), node: bandpass(300.0, 6000.0), index: None, id: None })
        .unwrap();
    assert_eq!(apply(&mut d, cmd), Ok(Changed::Ops("v1".into())));
    let display = DisplayDoc { show: Show::Raw, ..DisplayDoc::default() };
    assert_eq!(
        apply(&mut d, SessionCommand::SetDisplay { view: "v1".into(), display }),
        Ok(Changed::Display("v1".into()))
    );
}

#[test]
fn test_plugin_data_is_set_and_removed() {
    let mut d = opened();
    let data = serde_json::json!({"sorting": "/d/rec.kilosort4.sorting.zarr"});
    let cmd = SessionCommand::SetPluginData { view: "v1".into(), plugin: "synapse".into(), data: data.clone() };
    assert_eq!(apply(&mut d, cmd), Ok(Changed::Plugin("v1".into(), "synapse".into())));
    assert_eq!(d.views[0].plugins["synapse"], data);
    let back = SessionDoc::from_json(&d.to_json()).unwrap();
    assert_eq!(back, d);
    apply(
        &mut d,
        SessionCommand::SetPluginData { view: "v1".into(), plugin: "synapse".into(), data: serde_json::Value::Null },
    )
    .unwrap();
    assert!(d.views[0].plugins.is_empty());
}

#[test]
fn test_graph_commands_branch_a_recording() {
    let mut d = opened();
    apply(&mut d, SessionCommand::AddOp { view: "v1".into(), node: bandpass(300.0, 6000.0), index: None, id: None })
        .unwrap();
    // A second branch off the recording: a low-pass into a new view
    let lp: Node =
        serde_json::from_value(serde_json::json!({"op": "iir", "band": "lowpass", "cutoff": [300.0]})).unwrap();
    apply(
        &mut d,
        SessionCommand::AddNode {
            kind: NodeKind::Op { enabled: true, node: lp },
            x: 260.0,
            y: 150.0,
            id: Some("lfp_band".into()),
            after: Some("s1".into()),
        },
    )
    .unwrap();
    apply(
        &mut d,
        SessionCommand::AddNode {
            kind: view_kind("LFP".into()),
            x: 520.0,
            y: 150.0,
            id: None,
            after: Some("lfp_band".into()),
        },
    )
    .unwrap();
    assert_eq!(d.views.len(), 2);
    assert_eq!(d.views[1].name, "LFP");
    assert_eq!(d.views[1].ops[0].id, "lfp_band");
    // Editing the shared recording's branch leaves the other alone
    apply(&mut d, SessionCommand::EnableNode { id: "iir".into(), enabled: false }).unwrap();
    assert!(!d.views[0].ops[0].enabled && d.views[1].ops[0].enabled);
    // A view cut off its source is no longer a view
    apply(&mut d, SessionCommand::Disconnect { to: "v2".into() }).unwrap();
    assert_eq!(d.views.len(), 1);
    assert!(
        apply(&mut d, SessionCommand::Connect { from: "v1".into(), to: "v2".into() }).is_err(),
        "a view has no output"
    );
    apply(&mut d, SessionCommand::MoveNodes { moves: vec![NodeMove { id: "v2".into(), x: 10.0, y: 20.0 }] }).unwrap();
    assert_eq!((d.graph.node("v2").unwrap().x, d.graph.node("v2").unwrap().y), (10.0, 20.0));
    apply(&mut d, SessionCommand::RemoveNodes { nodes: vec!["v2".into(), "lfp_band".into()] }).unwrap();
    assert_eq!(d.graph.nodes.len(), 3);
}

#[test]
fn a_whole_graph_from_kitchen_is_one_step_and_checked() {
    let mut d = opened();
    let mut g = d.graph.clone();
    let p = crate::kitchen::to_pipeline(&g);
    let (back, errors) = crate::kitchen::to_graph(&p, &g, &|_| None);
    assert!(errors.is_empty());
    assert_eq!(apply(&mut d, SessionCommand::SetGraph { graph: back }), Ok(Changed::Graph));
    // Two inputs into one node
    let (s, v) = (g.nodes[0].id.clone(), g.nodes[1].id.clone());
    g.edges.push(crate::graph::EdgeDoc { from: s.clone(), to: v });
    assert!(apply(&mut d, SessionCommand::SetGraph { graph: g.clone() }).is_err());
    // An edge to a node that is not there
    g.edges.pop();
    g.edges.push(crate::graph::EdgeDoc { from: s, to: "nowhere".into() });
    assert!(apply(&mut d, SessionCommand::SetGraph { graph: g }).is_err());
}

#[test]
fn test_epochs_and_placements() {
    let mut d = opened();
    let e = EpochDoc {
        id: String::new(),
        recording: "/data/rec.bin".into(),
        name: String::new(),
        kind: "stimulus".into(),
        start_sec: 2.0,
        end_sec: 3.5,
        notes: String::new(),
    };
    apply(&mut d, SessionCommand::SetEpoch { epoch: e.clone() }).unwrap();
    assert_eq!((d.epochs[0].id.as_str(), d.epochs[0].name.as_str()), ("e1", "stimulus 1"));
    assert!(
        apply(&mut d, SessionCommand::SetEpoch { epoch: EpochDoc { end_sec: 1.0, ..e.clone() } }).is_err(),
        "ends before it starts"
    );
    apply(&mut d, SessionCommand::SetEpoch { epoch: EpochDoc { id: "e1".into(), name: "tone".into(), ..e } }).unwrap();
    assert_eq!((d.epochs.len(), d.epochs[0].name.as_str()), (1, "tone"));
    apply(&mut d, SessionCommand::RemoveEpoch { id: "e1".into() }).unwrap();
    // Event sets: ids given, the look clamped, removed by id
    let set = EventSetDoc {
        tick_height: 3.0,
        tick_width: 0.0,
        ..EventSetDoc::new("/r.bin".into(), "", "/r.dspk/events/a.parquet".into())
    };
    apply(&mut d, SessionCommand::SetEventSet { set }).unwrap();
    let s = &d.event_sets[0];
    assert_eq!((s.id.as_str(), s.name.as_str(), s.tick_height, s.tick_width), ("ev1", "events 1", 1.0, 0.5));
    apply(&mut d, SessionCommand::RemoveEventSet { id: "ev1".into() }).unwrap();
    assert!(d.event_sets.is_empty());
    // Several epochs at once, or none when one is invalid
    let ep = |a: f64, b: f64| EpochDoc {
        id: String::new(),
        recording: "/r.bin".into(),
        name: String::new(),
        kind: "response".into(),
        start_sec: a,
        end_sec: b,
        notes: String::new(),
    };
    assert!(apply(&mut d, SessionCommand::SetEpochs { epochs: vec![ep(1.0, 2.0), ep(3.0, 2.0)] }).is_err());
    assert!(d.epochs.is_empty(), "nothing added");
    apply(&mut d, SessionCommand::SetEpochs { epochs: vec![ep(1.0, 2.0), ep(3.0, 4.0)] }).unwrap();
    assert_eq!(d.epochs.len(), 2);
    apply(&mut d, SessionCommand::PlaceRecording { path: "/data/rec.bin".into(), source: None, start_sec: 60.0 })
        .unwrap();
    apply(&mut d, SessionCommand::PlaceRecording { path: "/data/rec.bin".into(), source: None, start_sec: 90.0 })
        .unwrap();
    assert_eq!((d.placements.len(), d.placements[0].start_sec), (1, 90.0));
    let back = SessionDoc::from_json(&d.to_json()).unwrap();
    assert_eq!(back.placements, d.placements);
}

#[test]
fn test_recipes_make_override_edit_ungroup() {
    let mut d = opened();
    apply(&mut d, SessionCommand::AddOp { view: "v1".into(), node: bandpass(300.0, 6000.0), index: None, id: None })
        .unwrap();
    apply(&mut d, SessionCommand::AddOp { view: "v1".into(), node: Node::Cmr {}, index: None, id: None }).unwrap();
    let before = d.views[0].ops.iter().map(|o| o.node.clone()).collect::<Vec<_>>();
    apply(
        &mut d,
        SessionCommand::MakeRecipe { nodes: vec!["cmr".into(), "iir".into()], name: "Spikes".into(), labels: vec![] },
    )
    .unwrap();
    assert_eq!(d.graph.nodes.len(), 3, "source, recipe, view");
    assert_eq!(d.views[0].ops.iter().map(|o| o.node.clone()).collect::<Vec<_>>(), before, "the view runs the same ops");
    assert_eq!(d.recipes["Spikes"].labels, ["filter", "reference"]);
    // A use's own value, then the recipe's (every use follows)
    apply(
        &mut d,
        SessionCommand::SetRecipeOverride {
            id: "spikes".into(),
            key: "iir.cutoff".into(),
            value: serde_json::json!([500.0, 5000.0]),
        },
    )
    .unwrap();
    assert_eq!(d.views[0].ops[0].node, bandpass(500.0, 5000.0));
    assert!(
        apply(
            &mut d,
            SessionCommand::SetRecipeOverride {
                id: "spikes".into(),
                key: "iir.cutoff".into(),
                value: serde_json::json!([500.0])
            }
        )
        .is_err(),
        "a band-pass needs two cutoffs"
    );
    apply(
        &mut d,
        SessionCommand::SetRecipeOverride {
            id: "spikes".into(),
            key: "iir.cutoff".into(),
            value: serde_json::Value::Null,
        },
    )
    .unwrap();
    apply(
        &mut d,
        SessionCommand::SetRecipeOp { recipe: "Spikes".into(), op: "iir".into(), node: bandpass(250.0, 7000.0) },
    )
    .unwrap();
    assert_eq!((d.views[0].ops[0].node.clone(), d.recipes["Spikes"].version), (bandpass(250.0, 7000.0), 2));
    apply(&mut d, SessionCommand::Ungroup { id: "spikes".into() }).unwrap();
    assert_eq!(d.graph.nodes.len(), 4);
    assert_eq!(d.views[0].ops[0].node, bandpass(250.0, 7000.0));
    // Not a chain
    assert!(
        apply(&mut d, SessionCommand::MakeRecipe { nodes: vec!["s1".into()], name: "x".into(), labels: vec![] })
            .is_err()
    );
}

/// An override of the wrong type is refused, not kept and left out of the chain.
#[test]
fn a_mistyped_recipe_override_is_refused() {
    let mut d = opened();
    apply(&mut d, SessionCommand::AddOp { view: "v1".into(), node: bandpass(300.0, 6000.0), index: None, id: None })
        .unwrap();
    apply(&mut d, SessionCommand::MakeRecipe { nodes: vec!["iir".into()], name: "Band".into(), labels: vec![] })
        .unwrap();
    let before = d.clone();
    let mistyped =
        SessionCommand::SetRecipeOverride { id: "band".into(), key: "iir.cutoff".into(), value: "fast".into() };
    let error = apply(&mut d, mistyped).unwrap_err();
    assert!(matches!(&error, CommandError::Invalid(m) if m.starts_with("iir: ")), "{error}");
    assert_eq!(d, before);
}

#[test]
fn test_a_shared_op_is_not_moved_by_one_view() {
    let mut d = opened();
    apply(&mut d, SessionCommand::AddOp { view: "v1".into(), node: Node::Cmr {}, index: None, id: None }).unwrap();
    apply(&mut d, SessionCommand::AddOp { view: "v1".into(), node: bandpass(300.0, 6000.0), index: None, id: None })
        .unwrap();
    apply(
        &mut d,
        SessionCommand::AddNode {
            kind: view_kind("other".into()),
            x: 0.0,
            y: 0.0,
            id: None,
            after: Some("cmr".into()),
        },
    )
    .unwrap();
    assert!(apply(&mut d, SessionCommand::MoveOp { view: "v1".into(), op: "cmr".into(), index: 1 }).is_err());
    assert_eq!(d.view("v2").unwrap().ops.len(), 1, "the other view keeps cmr");
}

/// The Pipeline: the only output removed, then a new one added and connected: it is the view shown.
#[test]
fn test_an_output_removed_then_reconnected_is_the_active_view() {
    let mut d = opened();
    apply(&mut d, SessionCommand::AddOp { view: "v1".into(), node: bandpass(300.0, 6000.0), index: None, id: None })
        .unwrap();
    apply(&mut d, SessionCommand::RemoveNodes { nodes: vec!["v1".into()] }).unwrap();
    assert!(d.views.is_empty() && d.active().is_none());
    apply(&mut d, SessionCommand::AddNode { kind: view_kind("out".into()), x: 520.0, y: 0.0, id: None, after: None })
        .unwrap();
    let id = d.graph.nodes.iter().find(|n| matches!(n.kind, NodeKind::View { .. })).unwrap().id.clone();
    apply(&mut d, SessionCommand::Connect { from: "iir".into(), to: id.clone() }).unwrap();
    assert_eq!(d.views.len(), 1);
    assert_eq!(d.active().map(|v| v.id.as_str()), Some(id.as_str()));
}

#[test]
fn what_is_kept_for_the_projects_files_is_set_and_forgotten() {
    let mut doc = SessionDoc::default();
    let mut run = |json: &str| apply(&mut doc, serde_json::from_str(json).unwrap()).map(|c| (c, doc.clone()));
    let (changed, doc) = run(r#"{"command":"keep_original","name":"rec.bin","keep":true}"#).unwrap();
    assert_eq!((changed, doc.keep_original), (Changed::Files, vec!["rec.bin".to_string()]));
    let (_, doc) = run(r#"{"command":"keep_original","name":"rec.bin","keep":false}"#).unwrap();
    assert!(doc.keep_original.is_empty());
    let (_, doc) = run(r#"{"command":"set_video","name":"a.mp4","display":{"zoom":2}}"#).unwrap();
    assert_eq!(doc.videos["a.mp4"]["zoom"], 2);
    let (_, doc) = run(r#"{"command":"set_video","name":"a.mp4","display":null}"#).unwrap();
    assert!(doc.videos.is_empty());
}

#[test]
fn a_command_says_every_file_it_names() {
    let paths = |json: &str| {
        let mut command: SessionCommand = serde_json::from_str(json).unwrap();
        command.paths_mut().into_iter().map(|p| p.display().to_string()).collect::<Vec<_>>()
    };
    assert_eq!(paths(r#"{"command":"open_view","recording":{"path":"rec.bin"}}"#), ["rec.bin"]);
    let script = r#"{"command":"add_op","view":"v1","node":{"op":"script","path":"clip.py"}}"#;
    assert_eq!(paths(script), ["clip.py"]);
    let set = r#"{"command":"set_event_set","set":{"id":"","recording":"a.bin","name":"x","table":"t"}}"#;
    assert_eq!(paths(set), ["a.bin", "t"]);
    assert!(paths(r#"{"command":"close_view","view":"v1"}"#).is_empty());
}

#[test]
fn steps_are_added_and_set_by_the_catalogs_names() {
    let mut doc = opened();
    let view = doc.views[0].id.clone();
    let mut run = |json: serde_json::Value| apply(&mut doc, serde_json::from_value(json).unwrap()).map(|_| doc.clone());
    let params = serde_json::json!({ "band": "highpass", "cutoff_hz": 250 });
    let added = run(serde_json::json!({ "command": "add_step", "view": view, "op": "iir", "params": params })).unwrap();
    let Node::Iir { band: Band::Highpass, cutoff, order, .. } = &added.views[0].ops[0].node else {
        panic!("{:?}", added.views[0].ops)
    };
    assert_eq!((cutoff.as_slice(), added.views[0].ops[0].id.as_str()), ([250.0].as_slice(), "iir"));
    let order = *order;
    let set =
        serde_json::json!({ "command": "set_step", "view": view, "step": "iir", "params": { "cutoff_hz": 300.0 } });
    let doc_now = run(set).unwrap();
    assert!(
        matches!(&doc_now.views[0].ops[0].node, Node::Iir { cutoff, order: o, .. } if cutoff == &[300.0] && *o == order)
    );
    let wrong = serde_json::json!({ "command": "add_step", "view": view, "op": "notch", "params": { "hum": 50 } });
    let why = run(wrong).unwrap_err().to_string();
    assert!(why.starts_with("notch: ") && why.contains("Its parameters: "), "{why}");
    assert!(run(serde_json::json!({ "command": "add_step", "view": view, "op": "reverb" })).is_err());

    // A recipe is one step of the chain, its values set by the names `ops` gives them
    let recipe = crate::recipe::builtin().into_iter().find(|r| !r.ops.is_empty()).unwrap();
    let op = format!("recipe:{}", recipe.name);
    let step = serde_json::json!({ "command": "add_step", "view": view, "op": op, "id": "whole", "index": 0 });
    assert!(run(step.clone()).unwrap_err().to_string().contains("add_recipe"));
    run(serde_json::json!({ "command": "add_recipe", "recipe": recipe })).unwrap();
    let with = run(step).unwrap();
    assert_eq!(with.views[0].ops.len(), recipe.ops.len() + 1);
    assert!(with.views[0].ops[0].id.starts_with("whole."), "{:?}", with.views[0].ops[0].id);
}
