//! What a pin keeps, through every way a step is made, read, copied and changed, on the op with two
//! versions (`test_gain`: version 1 multiplies by the gain, version 2 by its square):
//!
//! ```text
//! cargo test -p dspk-session --features test-ops --test versions
//! ```

use dspk_pipeline::Node;
use dspk_session::catalog;
use dspk_session::command::{SessionCommand, apply};
use dspk_session::graph::NodeKind;
use dspk_session::kitchen::{to_graph, to_pipeline};
use dspk_session::session::SessionDoc;
use dspk_session::versions::updates;
use serde_json::{Value, json};

/// A view of `rec.bin`, its gain said as `node`.
fn project(node: Value) -> SessionDoc {
    let doc = json!({ "dspk_session": 1, "views": [{ "id": "v1", "name": "rec", "recording": { "path": "rec.bin" },
        "ops": [{ "id": "gain", "node": node }, { "id": "car", "node": { "op": "car" } }] }] });
    SessionDoc::from_json(&doc.to_string()).unwrap()
}

/// One made before pins.
fn old() -> SessionDoc {
    project(json!({ "op": "test_gain", "gain": 3.0 }))
}

fn run(doc: &mut SessionDoc, command: Value) -> Result<(), String> {
    let command: SessionCommand = serde_json::from_value(command).map_err(|e| e.to_string())?;
    apply(doc, command).map(|_| ()).map_err(|e| e.to_string())
}

/// The step's version and gain, in view `view`.
fn step(doc: &SessionDoc, view: &str, id: &str) -> (u32, f32) {
    let op = doc.view(view).and_then(|v| v.op(id)).unwrap_or_else(|| panic!("{id} in {view}"));
    match op.node {
        Node::TestGain { gain, .. } => (op.node.version(), gain),
        ref other => panic!("{other:?}"),
    }
}

#[test]
fn opening_pins_an_old_step_and_saving_keeps_it() {
    let doc = old();
    assert_eq!(step(&doc, "v1", "gain"), (1, 3.0));
    let again = SessionDoc::from_json(&doc.to_json()).unwrap();
    assert_eq!(again, doc);
    assert!(doc.to_json().contains("\"version\": 1"), "written with what it was made with");
    let newest = project(json!({ "op": "test_gain", "gain": 3.0, "version": 2 }));
    assert_eq!(step(&newest, "v1", "gain"), (2, 3.0));
}

#[test]
fn a_new_step_takes_the_newest_and_an_edited_one_keeps_its_own() {
    let mut doc = old();
    run(
        &mut doc,
        json!({ "command": "add_op", "view": "v1", "node": { "op": "test_gain", "gain": 2.0 }, "id": "new" }),
    )
    .unwrap();
    assert_eq!(step(&doc, "v1", "new"), (2, 2.0));
    run(
        &mut doc,
        json!({ "command": "add_step", "view": "v1", "op": "test_gain", "params": { "gain": 4.0 }, "id": "st" }),
    )
    .unwrap();
    assert_eq!(step(&doc, "v1", "st"), (2, 4.0));
    run(
        &mut doc,
        json!({ "command": "set_op", "view": "v1", "op": "gain", "node": { "op": "test_gain", "gain": 5.0 } }),
    )
    .unwrap();
    assert_eq!(step(&doc, "v1", "gain"), (1, 5.0));
    run(&mut doc, json!({ "command": "set_step", "view": "v1", "step": "gain", "params": { "gain": 6.0 } })).unwrap();
    assert_eq!(step(&doc, "v1", "gain"), (1, 6.0));
    // Another op in its place is a new step
    run(
        &mut doc,
        json!({ "command": "set_op", "view": "v1", "op": "car", "node": { "op": "test_gain", "gain": 1.0 } }),
    )
    .unwrap();
    assert_eq!(step(&doc, "v1", "car"), (2, 1.0));
    // The version is not a parameter
    let set = json!({ "command": "set_step", "view": "v1", "step": "gain", "params": { "version": 2 } });
    assert!(run(&mut doc, set).is_err());
    assert_eq!(step(&doc, "v1", "gain").0, 1);
}

#[test]
fn a_whole_graph_put_back_keeps_the_pins() {
    let mut doc = old();
    let mut graph = serde_json::to_value(&doc.graph).unwrap();
    for n in graph["nodes"].as_array_mut().unwrap() {
        if n["id"] == "gain" {
            n["kind"]["node"].as_object_mut().unwrap().remove("version");
        }
    }
    run(&mut doc, json!({ "command": "set_graph", "graph": graph })).unwrap();
    assert_eq!(step(&doc, "v1", "gain").0, 1);
}

#[test]
fn a_pipeline_of_kitchen_carries_the_pins() {
    let doc = old();
    let mut pipeline = to_pipeline(&doc.graph);
    assert_eq!((pipeline.nodes["gain"].version, pipeline.nodes["car"].version), (Some(1), None));
    assert!(!pipeline.nodes["gain"].params.contains_key("version"));
    let template = |op: &str| catalog::template(op, &[]);
    let version = |graph: &dspk_session::graph::GraphDoc| match &graph.node("gain").unwrap().kind {
        NodeKind::Op { node, .. } => node.version(),
        other => panic!("{other:?}"),
    };
    let (back, errors) = to_graph(&pipeline, &doc.graph, &template);
    assert!(errors.is_empty(), "{errors:?}");
    assert_eq!(version(&back), 1);
    pipeline.nodes.get_mut("gain").unwrap().version = Some(2);
    assert_eq!(version(&to_graph(&pipeline, &doc.graph, &template).0), 2);
    pipeline.nodes.get_mut("gain").unwrap().version = Some(3);
    let (_, errors) = to_graph(&pipeline, &doc.graph, &template);
    assert_eq!(errors.len(), 1, "{errors:?}");

    let catalog = catalog::kitchen_catalog(&[], &[]);
    let spec = catalog.get("test_gain").unwrap();
    assert_eq!((spec.version, spec.versions.len()), (2, 2));
}

#[test]
fn an_update_is_told_taken_and_given_back() {
    let mut doc = old();
    let found = updates(&doc);
    assert_eq!(found.len(), 1);
    let update = &found[0];
    assert_eq!((update.step.as_str(), update.pinned, update.newest), ("gain", 1, 2));
    assert_eq!((update.op.as_str(), update.views.as_slice()), ("test_gain", ["v1".to_string()].as_slice()));
    assert!(update.changed.contains("squared"), "{}", update.changed);

    let before = doc.clone();
    run(&mut doc, json!({ "command": "take_version", "step": "gain" })).unwrap();
    assert_eq!((step(&doc, "v1", "gain"), updates(&doc).len()), ((2, 3.0), 0));
    run(&mut doc, json!({ "command": "take_version", "step": "gain", "version": 1 })).unwrap();
    assert_eq!(doc, before);
    for (step, version) in [("gain", 3), ("car", 2), ("nothing", 1), ("v1", 1)] {
        assert!(
            run(&mut doc, json!({ "command": "take_version", "step": step, "version": version })).is_err(),
            "{step}"
        );
        assert_eq!(doc, before, "a refused edit changes nothing");
    }
}

#[test]
fn a_recipe_carries_the_pins_and_takes_a_version_for_every_use() {
    let mut doc = old();
    run(&mut doc, json!({ "command": "make_recipe", "nodes": ["gain", "car"], "name": "Both" })).unwrap();
    let id = doc.graph.nodes.iter().find(|n| matches!(n.kind, NodeKind::Recipe { .. })).unwrap().id.clone();
    let gain = format!("{id}.gain");
    assert_eq!(step(&doc, "v1", &gain).0, 1, "made of an old step");
    // The library's file of it, put in another project
    let file = serde_json::to_value(&doc.recipes["Both"]).unwrap();
    let mut other = old();
    run(&mut other, json!({ "command": "add_recipe", "recipe": file })).unwrap();
    assert_eq!(other.recipes["Both"].ops[0].node.version(), 1);

    let found = updates(&doc);
    assert_eq!((found[0].step.as_str(), found[0].recipe.as_deref()), (gain.as_str(), Some("Both")));
    let version = doc.recipes["Both"].version;
    run(&mut doc, json!({ "command": "take_version", "step": gain })).unwrap();
    assert_eq!((step(&doc, "v1", &gain).0, doc.recipes["Both"].version), (2, version + 1));
}
