//! The session's graph as a kitchen pipeline ([`kitchen_contract::Pipeline`]), for kitchen's
//! Pipeline workspace, and back (plan 56, P1).
//!
//! A projection: the [`GraphDoc`] stays the truth and keeps what a kitchen pipeline has no place
//! for (a source's recording, a view's display and plugin state, an op's tables). kitchen's
//! parameters are single values, so lists are flattened here (the user's choice, 2026-12-02;
//! kitchen's standard is unchanged):
//!
//! - IIR `cutoff`: one value → `cutoff_hz`; `[low, high]` → `low_hz`, `high_hz`.
//! - Laplacian `grid` → `rows`, `cols`.
//! - A script's `params` object → one parameter per name (op `script:<path>`).
//! - Tables (Remap `pairs`, SOS `sections`, FIR `taps`, merges) are not parameters: they stay in
//!   the node, edited by the app's own editors or in the file.
//!
//! The shapes:
//!
//! | Graph node | Pipeline |
//! |---|---|
//! | Source | `sources[id] = "signal"`, placed in `layout.sources` |
//! | Op | `nodes[id] = {op: <dspk op>, params, version, enabled, at}`; port `signal` in and out |
//! | Recipe use | `nodes[id] = {op: "recipe:<name>", params: overrides as `<op>__<key>`}` |
//! | View | output `view:<id>` (shown, not written) |
//! | Write | output `<id>` (written) |
//!
//! [`to_graph`] rebuilds the graph from an edited pipeline, taking from the graph it came from
//! whatever the pipeline does not hold; a node new to the graph starts from the app's template.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

use dspk_pipeline::Node;
use kitchen_contract::{Edge, Endpoint, Layout, Node as KNode, PIPELINE_VERSION, ParamValue, Pipeline, Type};
use serde_json::{Map, Value};

use crate::graph::{EdgeDoc, GraphDoc, GraphNode, NodeKind};
use crate::session::DisplayDoc;

/// The app's name in a pipeline.
pub const APP: &str = "dspk";
/// What flows between dspk ops.
pub const SIGNAL: &str = "signal";
/// The prefix of a view's output.
pub const VIEW_PREFIX: &str = "view:";
/// The prefix of a recipe use's op.
pub const RECIPE_PREFIX: &str = "recipe:";
/// The prefix of a script's op.
pub const SCRIPT_PREFIX: &str = "script:";

/// A recipe override's key (`bp.order`) as a kitchen parameter's name (`bp__order`: kitchen's
/// names are letters, digits and `_`).
pub fn recipe_param(key: &str) -> String {
    key.replacen('.', "__", 1)
}

/// The override key of a recipe parameter (`bp__order` → `bp.order`).
pub fn override_key(param: &str) -> String {
    param.replacen("__", ".", 1)
}

/// `graph` as a kitchen pipeline.
pub fn to_pipeline(graph: &GraphDoc) -> Pipeline {
    let mut p = Pipeline {
        version: PIPELINE_VERSION,
        app: APP.into(),
        sources: BTreeMap::new(),
        nodes: BTreeMap::new(),
        edges: Vec::new(),
        outputs: BTreeMap::new(),
        layout: Layout::default(),
    };
    for n in &graph.nodes {
        match &n.kind {
            NodeKind::Source { .. } => {
                p.sources.insert(n.id.clone(), Type::new(SIGNAL));
                p.layout.sources.insert(n.id.clone(), [n.x, n.y]);
            }
            NodeKind::Op { enabled, node } => {
                let (op, params) = op_params(node);
                let version = (node.versions().len() > 1).then(|| node.version());
                let at = Some([n.x, n.y]);
                p.nodes.insert(n.id.clone(), KNode { op, params, version, enabled: *enabled, label: None, at });
            }
            NodeKind::Recipe { recipe, enabled, overrides } => {
                let params = overrides.iter().filter_map(|(k, v)| Some((recipe_param(k), scalar(v)?))).collect();
                p.nodes.insert(
                    n.id.clone(),
                    KNode {
                        op: format!("{RECIPE_PREFIX}{recipe}"),
                        params,
                        version: None,
                        enabled: *enabled,
                        label: None,
                        at: Some([n.x, n.y]),
                    },
                );
            }
            NodeKind::View { .. } | NodeKind::Write {} => {
                let name = output_name(n);
                p.layout.outputs.insert(name.clone(), [n.x, n.y]);
                if let Some(from) = graph.input(&n.id) {
                    p.outputs.insert(name, endpoint(graph, from));
                }
            }
        }
    }
    for e in &graph.edges {
        if p.nodes.contains_key(&e.to) {
            p.edges.push(Edge(endpoint(graph, &e.from), Endpoint::port(&e.to, SIGNAL)));
        }
    }
    p
}

/// What [`to_graph`] could not carry over.
#[derive(Debug, Clone, PartialEq)]
pub struct MappingError {
    /// The node or output.
    pub id: String,
    pub message: String,
}

impl std::fmt::Display for MappingError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.id, self.message)
    }
}

/// `pipeline` with every source, node and output whose id is in `taken` renamed (`teager_kaiser`
/// → `teager_kaiser_2`), and the new ids by old. The canvas shows one recording's part of the
/// session and names what is added after the op (or the recording) without seeing the rest; a
/// name another recording's chain already holds would join that chain when merged back, and the
/// node would vanish from the canvas into it.
pub fn rename_apart(pipeline: &Pipeline, taken: &BTreeSet<String>) -> (Pipeline, BTreeMap<String, String>) {
    let mut used: BTreeSet<String> = taken.clone();
    used.extend(pipeline.sources.keys().cloned());
    used.extend(pipeline.nodes.keys().cloned());
    used.extend(pipeline.outputs.keys().map(|n| n.strip_prefix(VIEW_PREFIX).unwrap_or(n).to_string()));
    let mut fresh = |id: &str| {
        let new = (2..).map(|i| format!("{id}_{i}")).find(|c| !used.contains(c)).unwrap();
        used.insert(new.clone());
        new
    };
    let mut renamed = BTreeMap::new();
    for id in pipeline.sources.keys().chain(pipeline.nodes.keys()) {
        if taken.contains(id) {
            renamed.insert(id.clone(), fresh(id));
        }
    }
    let mut outputs = BTreeMap::new();
    for name in pipeline.outputs.keys() {
        let (prefix, id) = name.strip_prefix(VIEW_PREFIX).map_or(("", name.as_str()), |id| (VIEW_PREFIX, id));
        if taken.contains(id) {
            outputs.insert(name.clone(), format!("{prefix}{}", fresh(id)));
        }
    }
    if renamed.is_empty() && outputs.is_empty() {
        return (pipeline.clone(), renamed);
    }
    let node = |id: &String| renamed.get(id).unwrap_or(id).clone();
    let end = |e: &Endpoint| Endpoint { node: node(&e.node), port: e.port.clone() };
    let output = |n: &String| outputs.get(n).unwrap_or(n).clone();
    let out = Pipeline {
        sources: pipeline.sources.iter().map(|(k, v)| (node(k), v.clone())).collect(),
        nodes: pipeline.nodes.iter().map(|(k, v)| (node(k), v.clone())).collect(),
        edges: pipeline.edges.iter().map(|Edge(a, b)| Edge(end(a), end(b))).collect(),
        outputs: pipeline.outputs.iter().map(|(k, v)| (output(k), end(v))).collect(),
        layout: Layout {
            sources: pipeline.layout.sources.iter().map(|(k, v)| (node(k), *v)).collect(),
            outputs: pipeline.layout.outputs.iter().map(|(k, v)| (output(k), *v)).collect(),
        },
        ..pipeline.clone()
    };
    (out, renamed)
}

/// The graph `pipeline` describes, `base` giving what a pipeline does not hold (recordings, view
/// displays, tables, node values not shown as parameters). `template(op)` is a new op's node
/// (the catalog's, so with its newest version), for nodes that are not in `base`; a version the
/// pipeline says is the one the node gets. Each node that cannot be made is reported
/// and left out.
pub fn to_graph(
    pipeline: &Pipeline,
    base: &GraphDoc,
    template: &dyn Fn(&str) -> Option<Node>,
) -> (GraphDoc, Vec<MappingError>) {
    let mut out = GraphDoc::default();
    let mut errors = Vec::new();
    let err = |id: &str, message: String| MappingError { id: id.to_string(), message };

    for (id, place) in pipeline.sources.keys().map(|id| (id, pipeline.layout.sources.get(id))) {
        match base.node(id) {
            Some(n @ GraphNode { kind: NodeKind::Source { .. }, .. }) => {
                let [x, y] = place.copied().unwrap_or([n.x, n.y]);
                out.nodes.push(GraphNode { x, y, ..n.clone() });
            }
            _ => errors.push(err(id, "a source needs a recording: add it from the app".into())),
        }
    }

    for (id, k) in &pipeline.nodes {
        let [x, y] = k.at.unwrap_or_else(|| base.node(id).map_or([0.0, 0.0], |n| [n.x, n.y]));
        let kind = if let Some(recipe) = k.op.strip_prefix(RECIPE_PREFIX) {
            // Overrides a parameter cannot hold (a list: `bp.cutoff`) stay as they were
            let mut overrides: BTreeMap<String, Value> = match base.node(id).map(|n| &n.kind) {
                Some(NodeKind::Recipe { recipe: r, overrides, .. }) if r == recipe => {
                    overrides.iter().filter(|(_, v)| scalar(v).is_none()).map(|(k, v)| (k.clone(), v.clone())).collect()
                }
                _ => BTreeMap::new(),
            };
            overrides.extend(k.params.iter().map(|(key, v)| (override_key(key), v.to_json())));
            Ok(NodeKind::Recipe { recipe: recipe.to_string(), enabled: k.enabled, overrides })
        } else {
            let start = match base.node(id).map(|n| &n.kind) {
                Some(NodeKind::Op { node, .. }) if op_params(node).0 == k.op => Some(node.clone()),
                _ => template(&k.op),
            };
            match start {
                Some(node) => with_params(&node, &k.params).and_then(|mut node| {
                    if let Some(version) = k.version {
                        node.take_version(version)?;
                    }
                    Ok(NodeKind::Op { enabled: k.enabled, node })
                }),
                None => Err(format!("no operation {:?}", k.op)),
            }
        };
        match kind {
            Ok(kind) => out.nodes.push(GraphNode { id: id.clone(), x, y, kind }),
            Err(e) => errors.push(err(id, e)),
        }
    }

    for (name, from) in &pipeline.outputs {
        let id = name.strip_prefix(VIEW_PREFIX).unwrap_or(name);
        // kitchen names an output taken straight off a source after it (`s2`): one id per node
        let taken = |id: &str| pipeline.sources.contains_key(id) || pipeline.nodes.contains_key(id);
        let renamed;
        let id = if taken(id) {
            renamed = (1..)
                .map(|i| format!("{id}_view{i}"))
                .find(|c| !taken(c) && !pipeline.outputs.contains_key(c))
                .unwrap();
            renamed.as_str()
        } else {
            id
        };
        let [x, y] = pipeline
            .layout
            .outputs
            .get(name)
            .copied()
            .unwrap_or_else(|| base.node(id).map_or([0.0, 0.0], |n| [n.x, n.y]));
        // An output new in kitchen (its canvas names one after its node and port, `iir_signal`)
        // is a View, so Explore shows it; a Write is made from Outputs › Write and stays one
        let new_view = || NodeKind::View {
            name: id.to_string(),
            drv_id: None,
            display: DisplayDoc::default(),
            plugins: BTreeMap::new(),
        };
        let kind = match (base.node(id).map(|n| &n.kind), name.starts_with(VIEW_PREFIX)) {
            (Some(k @ NodeKind::View { .. }), true) | (Some(k @ NodeKind::Write {}), false) => k.clone(),
            (Some(NodeKind::Write {}), true) => new_view(),
            (Some(_), false) => NodeKind::Write {},
            (Some(_), true) | (None, _) => new_view(),
        };
        out.nodes.push(GraphNode { id: id.to_string(), x, y, kind });
        out.edges.push(EdgeDoc { from: from.node.clone(), to: id.to_string() });
    }

    let ids: BTreeSet<&str> = out.nodes.iter().map(|n| n.id.as_str()).collect();
    let mut edges: Vec<EdgeDoc> =
        pipeline.edges.iter().map(|Edge(from, to)| EdgeDoc { from: from.node.clone(), to: to.node.clone() }).collect();
    edges.append(&mut out.edges);
    out.edges = edges.into_iter().filter(|e| ids.contains(e.from.as_str()) && ids.contains(e.to.as_str())).collect();
    (out, errors)
}

/// A view's or a write's output name.
fn output_name(n: &GraphNode) -> String {
    match n.kind {
        NodeKind::View { .. } => format!("{VIEW_PREFIX}{}", n.id),
        _ => n.id.clone(),
    }
}

/// Where `id`'s signal leaves: a source's bare name, else the node's `signal` port.
fn endpoint(graph: &GraphDoc, id: &str) -> Endpoint {
    match graph.node(id).map(|n| &n.kind) {
        Some(NodeKind::Source { .. }) => Endpoint::source(id),
        _ => Endpoint::port(id, SIGNAL),
    }
}

/// A dspk node's op id and its parameters, flattened.
pub fn op_params(node: &Node) -> (String, BTreeMap<String, ParamValue>) {
    let Ok(Value::Object(mut map)) = serde_json::to_value(node) else { return (String::new(), BTreeMap::new()) };
    if !matches!(node, Node::Script { .. }) {
        // Which version made the numbers is not a parameter: it is taken on its own
        map.remove("version");
    }
    let tag = map.remove("op").and_then(|v| v.as_str().map(str::to_string)).unwrap_or_default();
    let mut params = BTreeMap::new();
    let mut put = |k: &str, v: &Value| {
        if let Some(p) = scalar(v) {
            params.insert(k.to_string(), p);
        }
    };
    let op = match (tag.as_str(), node) {
        ("script", Node::Script { path, params: values }) => {
            for (k, v) in values {
                put(k, v);
            }
            return (format!("{SCRIPT_PREFIX}{}", path.display()), params);
        }
        _ => tag,
    };
    for (k, v) in &map {
        match (op.as_str(), k.as_str(), v) {
            ("iir", "cutoff", Value::Array(a)) if a.len() == 1 => put("cutoff_hz", &a[0]),
            ("iir", "cutoff", Value::Array(a)) if a.len() == 2 => {
                put("low_hz", &a[0]);
                put("high_hz", &a[1]);
            }
            ("laplacian", "grid", Value::Array(a)) if a.len() == 2 => {
                put("rows", &a[0]);
                put("cols", &a[1]);
            }
            _ => put(k, v),
        }
    }
    (op, params)
}

/// `node` with `params` set (as [`op_params`] names them); fields not among them keep `node`'s.
pub fn with_params(node: &Node, params: &BTreeMap<String, ParamValue>) -> Result<Node, String> {
    if let Node::Script { path, params: values } = node {
        let mut values = values.clone();
        for (k, v) in params {
            values.insert(k.clone(), v.to_json());
        }
        return Ok(Node::Script { path: path.clone(), params: values });
    }
    let mut map: Map<String, Value> = match serde_json::to_value(node) {
        Ok(Value::Object(m)) => m,
        _ => return Err("not an operation".into()),
    };
    if params.contains_key("version") {
        return Err("`version` is not a parameter: take one with take_version".into());
    }
    let op = map.get("op").and_then(Value::as_str).unwrap_or_default().to_string();
    let get = |k: &str| params.get(k).map(ParamValue::to_json);
    for (k, v) in params {
        match (op.as_str(), k.as_str()) {
            ("iir", "cutoff_hz" | "low_hz" | "high_hz") | ("laplacian", "rows" | "cols") => {}
            // A table keeps its value (it is not a parameter); a name the op does not have is
            // left for deserializing to reject, with its reason
            _ if !matches!(map.get(k), Some(Value::Array(_) | Value::Object(_))) => {
                map.insert(k.clone(), v.to_json());
            }
            _ => {}
        }
    }
    match op.as_str() {
        "iir" => {
            let old: Vec<Value> = map.get("cutoff").and_then(Value::as_array).cloned().unwrap_or_default();
            // A band change keeps the edge it can: a high-pass's cutoff is the band's low edge, a
            // low-pass's its high edge
            let cutoff = match map.get("band").and_then(Value::as_str) {
                Some("bandpass" | "bandstop") => {
                    let low = get("low_hz").or_else(|| get("cutoff_hz")).or_else(|| old.first().cloned());
                    let high = get("high_hz").or_else(|| old.get(1).cloned());
                    [low, high].into_iter().flatten().collect()
                }
                band => {
                    let edge = if band == Some("highpass") { "low_hz" } else { "high_hz" };
                    let one = get("cutoff_hz").or_else(|| get(edge)).or_else(|| old.first().cloned());
                    one.into_iter().collect()
                }
            };
            map.insert("cutoff".into(), Value::Array(cutoff));
        }
        "laplacian" => {
            let old: Vec<Value> = map.get("grid").and_then(Value::as_array).cloned().unwrap_or_default();
            let rows = get("rows").or_else(|| old.first().cloned()).unwrap_or(Value::from(1));
            let cols = get("cols").or_else(|| old.get(1).cloned()).unwrap_or(Value::from(1));
            map.insert("grid".into(), Value::Array(vec![rows, cols]));
        }
        _ => {}
    }
    serde_json::from_value(Value::Object(map)).map_err(|e| e.to_string())
}

/// A script op's file (`script:<path>`).
pub fn script_path(op: &str) -> Option<PathBuf> {
    op.strip_prefix(SCRIPT_PREFIX).map(PathBuf::from)
}

/// A JSON value a kitchen parameter holds (not lists, objects or null).
fn scalar(v: &Value) -> Option<ParamValue> {
    match v {
        Value::Bool(_) | Value::Number(_) | Value::String(_) => ParamValue::from_json(v),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::session::RecordingRef;

    fn node(json: &str) -> Node {
        serde_json::from_str(json).unwrap()
    }

    fn graph() -> GraphDoc {
        let mut g = GraphDoc::default();
        let rec = RecordingRef {
            path: "a.bin".into(),
            source: None,
            channels: Some(vec![0, 1]),
            start_sec: None,
            end_sec: None,
        };
        let add = |g: &mut GraphDoc, id: &str, x: f32, kind: NodeKind| {
            g.nodes.push(GraphNode { id: id.into(), x, y: 10.0, kind });
        };
        add(&mut g, "s1", 0.0, NodeKind::Source { recording: rec });
        let bp = node(r#"{"op":"iir","band":"bandpass","cutoff":[300.0,6000.0],"order":4}"#);
        add(&mut g, "bp", 260.0, NodeKind::Op { enabled: true, node: bp });
        add(&mut g, "lap", 520.0, NodeKind::Op { enabled: false, node: node(r#"{"op":"laplacian","grid":[2,4]}"#) });
        let script = node(r#"{"op":"script","path":"scripts/clip.py","params":{"limit":3.5,"name":"x"}}"#);
        add(&mut g, "clip", 780.0, NodeKind::Op { enabled: true, node: script });
        let mut overrides = BTreeMap::new();
        overrides.insert("bp.order".to_string(), Value::from(2));
        overrides.insert("bp.cutoff".to_string(), serde_json::json!([250.0, 5000.0]));
        add(&mut g, "r1", 1040.0, NodeKind::Recipe { recipe: "spikes".into(), enabled: true, overrides });
        let view = NodeKind::View {
            name: "Spikes".into(),
            drv_id: Some("abc".into()),
            display: DisplayDoc::default(),
            plugins: BTreeMap::new(),
        };
        add(&mut g, "v1", 1300.0, view);
        add(&mut g, "w1", 1300.0, NodeKind::Write {});
        for (a, b) in [("s1", "bp"), ("bp", "lap"), ("lap", "clip"), ("clip", "r1"), ("r1", "v1"), ("bp", "w1")] {
            g.connect(a, b).unwrap();
        }
        g
    }

    #[test]
    fn a_graph_reads_as_a_kitchen_pipeline_and_comes_back_the_same() {
        let g = graph();
        let p = to_pipeline(&g);
        assert_eq!(p.sources["s1"], Type::new("signal"));
        let bp = &p.nodes["bp"];
        assert_eq!(
            (bp.op.as_str(), &bp.params["low_hz"], &bp.params["high_hz"]),
            ("iir", &ParamValue::Number(300.0), &ParamValue::Number(6000.0))
        );
        assert_eq!(p.nodes["lap"].params["cols"], ParamValue::Integer(4));
        assert!(!p.nodes["lap"].enabled);
        assert_eq!(p.nodes["clip"].op, "script:scripts/clip.py");
        assert_eq!(p.nodes["clip"].params["limit"], ParamValue::Number(3.5));
        assert_eq!(p.nodes["r1"].op, "recipe:spikes");
        assert_eq!(p.nodes["r1"].params["bp__order"], ParamValue::Integer(2));
        assert_eq!(p.outputs["view:v1"], Endpoint::port("r1", "signal"));
        assert_eq!(p.outputs["w1"], Endpoint::port("bp", "signal"));
        assert!(p.edges.contains(&Edge(Endpoint::source("s1"), Endpoint::port("bp", "signal"))));
        // Through kitchen's own JSON too
        let p: Pipeline = serde_json::from_str(&serde_json::to_string(&p).unwrap()).unwrap();

        let (back, errors) = to_graph(&p, &g, &|_| None);
        assert!(errors.is_empty(), "{errors:?}");
        let sorted = |g: &GraphDoc| {
            let mut n = g.nodes.clone();
            n.sort_by(|a, b| a.id.cmp(&b.id));
            let mut e = g.edges.clone();
            e.sort_by(|a, b| (&a.from, &a.to).cmp(&(&b.from, &b.to)));
            (n, e)
        };
        assert_eq!(sorted(&back), sorted(&g));
    }

    #[test]
    fn edits_in_kitchen_land_on_the_nodes() {
        let g = graph();
        let mut p = to_pipeline(&g);
        p.nodes.get_mut("bp").unwrap().params.insert("band".into(), ParamValue::Text("highpass".into()));
        p.nodes.get_mut("bp").unwrap().params.insert("low_hz".into(), ParamValue::Number(250.0));
        p.nodes.get_mut("clip").unwrap().params.insert("limit".into(), ParamValue::Integer(5));
        p.nodes.insert("car".into(), KNode::new("car"));
        p.edges.push(Edge(Endpoint::port("bp", "signal"), Endpoint::port("car", "signal")));
        let template = |op: &str| (op == "car").then(|| node(r#"{"op":"car"}"#));
        let (back, errors) = to_graph(&p, &g, &template);
        assert!(errors.is_empty(), "{errors:?}");
        let op = |id: &str| match &back.node(id).unwrap().kind {
            NodeKind::Op { node, .. } => serde_json::to_value(node).unwrap(),
            k => panic!("{k:?}"),
        };
        assert_eq!(op("bp")["band"], "highpass");
        assert_eq!(op("bp")["cutoff"], serde_json::json!([250.0]));
        assert_eq!(op("clip")["params"]["limit"], 5);
        assert_eq!(op("clip")["params"]["name"], "x");
        assert_eq!(back.input("car"), Some("bp"));
        // An output added on kitchen's canvas (named after its node and port) is a View
        p.outputs.insert("car_signal".into(), Endpoint::port("car", "signal"));
        let (back, errors) = to_graph(&p, &g, &template);
        assert!(errors.is_empty(), "{errors:?}");
        assert!(matches!(back.node("car_signal").unwrap().kind, NodeKind::View { .. }));
        assert!(matches!(back.node("w1").unwrap().kind, NodeKind::Write {}), "a Write stays one");
        p.outputs.remove("car_signal");
        // Taken straight off a source, named like it: a node of its own
        p.outputs.insert("s1".into(), Endpoint::source("s1"));
        let (back, _) = to_graph(&p, &g, &template);
        assert!(matches!(back.node("s1").unwrap().kind, NodeKind::Source { .. }));
        assert!(matches!(back.node("s1_view1").unwrap().kind, NodeKind::View { .. }));
        assert_eq!(back.input("s1_view1"), Some("s1"));
        p.outputs.remove("s1");
        // A source kitchen added has no recording
        p.sources.insert("s9".into(), Type::new("signal"));
        let (_, errors) = to_graph(&p, &g, &template);
        assert_eq!(errors.len(), 1);
    }
    /// A node added on the canvas under a name another recording's chain holds gets its own.
    #[test]
    fn names_held_aside_are_not_reused() {
        let mut p = Pipeline {
            version: PIPELINE_VERSION,
            app: String::new(),
            sources: BTreeMap::from([("s1".to_string(), Type::new(SIGNAL))]),
            nodes: BTreeMap::from([("teager_kaiser".to_string(), KNode::new("teager_kaiser".to_string()))]),
            edges: vec![Edge(Endpoint::source("s1"), Endpoint::port("teager_kaiser", SIGNAL))],
            outputs: BTreeMap::from([("view:v1".to_string(), Endpoint::port("teager_kaiser", SIGNAL))]),
            layout: Layout::default(),
        };
        p.layout.sources.insert("s1".into(), [1.0, 2.0]);
        let taken: BTreeSet<String> = ["s1", "teager_kaiser", "v1"].map(String::from).into();
        let (q, renamed) = rename_apart(&p, &taken);
        assert_eq!(renamed["s1"], "s1_2");
        assert_eq!(renamed["teager_kaiser"], "teager_kaiser_2");
        assert!(q.outputs.contains_key("view:v1_2"));
        assert_eq!(q.edges[0], Edge(Endpoint::source("s1_2"), Endpoint::port("teager_kaiser_2", SIGNAL)));
        assert_eq!(q.layout.sources["s1_2"], [1.0, 2.0]);
        // Nothing taken: unchanged
        assert_eq!(rename_apart(&p, &BTreeSet::new()).0, p);
    }
}
