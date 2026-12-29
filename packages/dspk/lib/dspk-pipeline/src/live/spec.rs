//! The spec of a chain on a live source, read and checked ([`check_live`]).

use std::collections::BTreeMap;

use dspk_ops::Stage;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::chain::{ChainPlan, CrossingParams, Purpose, Refusal, Step, op_name};
use crate::{Node, PipelineSpec};

/// Block length of a chain that does not say (ms).
pub const DEFAULT_BLOCK_MS: f64 = 10.0;

/// What a tap carries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LiveTapKind {
    /// Blocks of a signal.
    Samples,
    /// Threshold-crossing events.
    Events,
}

/// A named output of a chain.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LiveTap {
    pub name: String,
    /// The node it comes from.
    pub node: String,
    pub kind: LiveTapKind,
    /// Recorded next to the raw data.
    pub record: bool,
    /// Channel count of its output.
    pub channels: usize,
    /// Samples its frames lag the source (the look-ahead of the stencils before it).
    pub delay_samples: u64,
}

/// One device step of a chain, in order.
#[derive(Debug, Clone, PartialEq)]
pub struct LiveStep {
    pub node: String,
    pub op: String,
    /// The device stage (`None`: nothing to run, e.g. a tap on a remap folded into the read).
    pub stage: Option<Stage>,
}

/// A chain checked for a live input: what runs, in order, and what it publishes.
#[derive(Debug, Clone)]
pub struct LiveChain {
    /// The spec as configured (without its live additions).
    pub spec: PipelineSpec,
    /// The canonical JSON (with them), as a device reports it.
    pub spec_json: String,
    /// The device source the chain reads (`None`: the device's only one).
    pub source: Option<String>,
    pub block_ms: f64,
    /// Source channels read, in order (leading remaps fold into this).
    pub input_channels: Vec<usize>,
    pub steps: Vec<LiveStep>,
    /// The crossings node ending the chain, if any.
    pub crossings: Option<(String, CrossingParams)>,
    pub taps: Vec<LiveTap>,
    /// Samples the chain's output lags its input (0 until delayed ops are allowed).
    pub delay_samples: u64,
    /// Closed loop: the actuator every crossing fires (the device checks it has it).
    pub actuate: Option<String>,
}

/// The live additions of a spec.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LiveSettings {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub block_ms: Option<f64>,
    /// Closed loop: the actuator the chain's crossings fire, on the device.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub actuate: Option<Actuate>,
}

/// What a chain's crossings drive on the device (closed loop): one of the device's actuators.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Actuate {
    /// The device's actuator (`log` on every device; its contract's ports).
    pub actuator: String,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(untagged)]
enum TapDecl {
    Name(String),
    Full {
        name: String,
        #[serde(default)]
        record: bool,
    },
}

/// Splits a device spec (JSON or TOML) into the pipeline spec, its taps (node id → name, record)
/// and its live settings.
pub fn parse_live_spec(text: &str) -> Result<(PipelineSpec, BTreeMap<String, (String, bool)>, LiveSettings), String> {
    let mut value: Value = match serde_json::from_str(text) {
        Ok(v) => v,
        Err(json_err) => {
            let toml: toml::Value =
                toml::from_str(text).map_err(|e| format!("neither JSON ({json_err}) nor TOML ({e})"))?;
            serde_json::to_value(toml).map_err(|e| e.to_string())?
        }
    };
    let obj = value.as_object_mut().ok_or("a spec is an object")?;
    let settings: LiveSettings = match obj.remove("live") {
        Some(v) => serde_json::from_value(v).map_err(|e| format!("live: {e}"))?,
        None => LiveSettings::default(),
    };
    let mut taps = BTreeMap::new();
    if let Some(nodes) = obj.get_mut("nodes").and_then(Value::as_object_mut) {
        for (id, node) in nodes.iter_mut() {
            if let Some(tap) = node.as_object_mut().and_then(|n| n.remove("tap")) {
                let decl: TapDecl = serde_json::from_value(tap).map_err(|e| format!("node {id}: tap: {e}"))?;
                let (name, record) = match decl {
                    TapDecl::Name(n) => (n, false),
                    TapDecl::Full { name, record } => (name, record),
                };
                taps.insert(id.clone(), (name, record));
            }
        }
    }
    let spec: PipelineSpec = serde_json::from_value(value).map_err(|e| e.to_string())?;
    Ok((spec, taps, settings))
}

/// Checks a device spec against a live input of `channels` channels: the chain to run, or every
/// refusal (all of them, not only the first, so the app can mark each node).
pub fn check_live(text: &str, channels: usize) -> Result<LiveChain, Vec<Refusal>> {
    let (spec, mut tap_decls, settings) = parse_live_spec(text).map_err(|e| vec![Refusal::whole(e)])?;
    let mut refusals = Vec::new();

    // The chain, from its read
    let reads: Vec<&String> =
        spec.nodes.iter().filter(|(_, n)| matches!(n, Node::Read { .. })).map(|(id, _)| id).collect();
    let [read] = reads.as_slice() else {
        return Err(vec![Refusal::whole(format!("a live chain has one read node; this spec has {}", reads.len()))]);
    };
    let order = chain_order(&spec, read, &mut refusals)?;

    // The read: the device's source and channels
    let Node::Read { path, inputs, source, channels: read_channels, start, stop } = &spec.nodes[*read] else {
        unreachable!()
    };
    if path.is_some() || inputs.is_some() || start.is_some() || stop.is_some() {
        refusals.push(Refusal {
            node: (*read).clone(),
            op: "read".into(),
            reason: "a live chain reads the device's source: no path, inputs, start or stop".into(),
        });
    }
    let source_name = settings.source.clone().or_else(|| source.clone());
    let mut input_channels: Vec<usize> = read_channels.clone().unwrap_or_else(|| (0..channels).collect());
    if let Some(&bad) = input_channels.iter().find(|&&c| c >= channels) {
        refusals.push(Refusal {
            node: (*read).clone(),
            op: "read".into(),
            reason: format!("channel {bad} does not exist: the source has {channels}"),
        });
        input_channels.retain(|&c| c < channels);
    }

    // The chain after the read, planned as views and runs plan it (writes record the node before
    // them: they are not steps)
    let chain_nodes: Vec<(String, Node)> = order
        .iter()
        .skip(1)
        .filter(|id| !matches!(spec.nodes[*id], Node::Write { .. }))
        .map(|id| (id.clone(), spec.nodes[id].clone()))
        .collect();
    let (plan, refused) = crate::chain::plan_chain_all(&chain_nodes, &input_channels, Purpose::Live, None);
    refusals.extend(refused);
    let crossings = plan.crossings.clone();
    let mut steps: Vec<LiveStep> =
        plan.lead.iter().map(|(id, _)| LiveStep { node: id.clone(), op: "remap".into(), stage: None }).collect();
    steps.extend(plan.steps.iter().map(|s| LiveStep {
        node: s.id.clone(),
        op: s.op.clone(),
        stage: match &s.step {
            Step::Stage(stage) => Some(stage.clone()),
            Step::Reorder { order, .. } => Some(Stage::ReorderChannels { order: order.clone() }),
            // Refused live: never planned
            Step::Whiten(_) => None,
        },
    }));
    let taps = taps_of(&spec, &order, &plan, &mut tap_decls, &mut refusals);
    let (input_channels, delay) = (plan.read.clone(), plan.delay);
    // A tap on the read itself is the source's raw data, which every device publishes
    if let Some((name, _)) = tap_decls.remove(*read) {
        refusals.push(Refusal {
            node: (*read).clone(),
            op: "read".into(),
            reason: format!("tap {name}: the raw data is published already, under the source's name"),
        });
    }
    for (node, (name, _)) in tap_decls {
        refusals.push(Refusal {
            node,
            op: String::new(),
            reason: format!("tap {name}: the node is not part of the chain"),
        });
    }
    let mut names: Vec<&str> = taps.iter().map(|t| t.name.as_str()).collect();
    names.sort_unstable();
    if let Some(w) = names.windows(2).find(|w| w[0] == w[1]) {
        refusals.push(Refusal::whole(format!("two taps are named {}", w[0])));
    }
    let block_ms = settings.block_ms.unwrap_or(DEFAULT_BLOCK_MS);
    if !(block_ms > 0.0 && block_ms <= 10_000.0) {
        refusals.push(Refusal::whole(format!("live.block_ms {block_ms}: between 0 and 10 000 ms")));
    }
    if settings.actuate.is_some() && crossings.is_none() {
        refusals.push(Refusal::whole(
            "live.actuate: a closed loop is driven by a crossings node ending the chain; this chain has none",
        ));
    }
    if !refusals.is_empty() {
        return Err(refusals);
    }
    let spec_json = canonical_json(&spec, &taps, &settings);
    Ok(LiveChain {
        spec,
        spec_json,
        source: source_name,
        block_ms,
        input_channels,
        steps,
        crossings,
        taps,
        delay_samples: delay,
        actuate: settings.actuate.as_ref().map(|a| a.actuator.clone()),
    })
}

/// The nodes from `read` on, along the edges; what is not on that one line goes to `refusals`.
fn chain_order(spec: &PipelineSpec, read: &str, refusals: &mut Vec<Refusal>) -> Result<Vec<String>, Vec<Refusal>> {
    let mut order = vec![read.to_string()];
    loop {
        let last = order.last().cloned().unwrap_or_default();
        let next: Vec<&String> = spec.edges.iter().filter(|(from, _)| *from == last).map(|(_, to)| to).collect();
        match next.as_slice() {
            [] => break,
            [one] => {
                if order.contains(one) {
                    return Err(vec![Refusal::whole(format!("the edges loop back to {one}"))]);
                }
                order.push((*one).clone());
            }
            _ => {
                refusals.push(Refusal {
                    node: last.clone(),
                    op: op_name(&spec.nodes[&last]),
                    reason: "branches are planned; a live chain is one line of nodes for now".into(),
                });
                break;
            }
        }
    }
    for id in spec.nodes.keys() {
        if !order.contains(id) {
            refusals.push(Refusal {
                node: id.clone(),
                op: op_name(&spec.nodes[id]),
                reason: "not connected to the chain from the read".into(),
            });
        }
    }
    Ok(order)
}

/// The taps of a chain planned as `plan`, in order: the nodes `decls` names (taken from it), and
/// those a write records.
fn taps_of(
    spec: &PipelineSpec,
    order: &[String],
    plan: &ChainPlan,
    decls: &mut BTreeMap<String, (String, bool)>,
    refusals: &mut Vec<Refusal>,
) -> Vec<LiveTap> {
    // Each planned node's channels and delay after it, for its tap (a refused node has none)
    let mut at: BTreeMap<String, (usize, u64)> = BTreeMap::new();
    for (id, _) in &plan.lead {
        at.insert(id.clone(), (plan.read.len(), 0));
    }
    for s in &plan.steps {
        at.insert(s.id.clone(), (s.channels, s.delay));
    }
    if let Some((id, _)) = &plan.crossings {
        at.insert(id.clone(), (plan.steps.last().map_or(plan.read.len(), |s| s.channels), plan.delay));
    }
    let mut taps = Vec::new();
    let mut last_processing: Option<String> = None;
    for id in order.iter().skip(1) {
        let node = &spec.nodes[id];
        if let Node::Write { .. } = node {
            // Records the node before it
            match &last_processing {
                Some(prev) => match taps.iter_mut().find(|t: &&mut LiveTap| &t.node == prev) {
                    Some(tap) => tap.record = true,
                    None => {
                        let (name, _) = decls.remove(prev).unwrap_or_else(|| (prev.clone(), true));
                        let (channels, delay_samples) = at.get(prev).copied().unwrap_or((plan.read.len(), plan.delay));
                        taps.push(LiveTap {
                            name,
                            node: prev.clone(),
                            kind: kind_of(&plan.crossings, prev),
                            record: true,
                            channels,
                            delay_samples,
                        });
                    }
                },
                None => refusals.push(Refusal {
                    node: id.clone(),
                    op: op_name(node),
                    reason: "a write needs a processing node before it: the raw data is always recorded".into(),
                }),
            }
            continue;
        }
        let Some(&(channels, delay_samples)) = at.get(id) else { continue };
        last_processing = Some(id.clone());
        if let Some((name, record)) = decls.remove(id) {
            taps.push(LiveTap {
                name,
                node: id.clone(),
                kind: kind_of(&plan.crossings, id),
                record,
                channels,
                delay_samples,
            });
        }
    }
    taps
}

fn kind_of(crossings: &Option<(String, CrossingParams)>, node: &str) -> LiveTapKind {
    if crossings.as_ref().is_some_and(|(id, _)| id == node) { LiveTapKind::Events } else { LiveTapKind::Samples }
}

/// The spec with its live additions put back, as JSON.
fn canonical_json(spec: &PipelineSpec, taps: &[LiveTap], settings: &LiveSettings) -> String {
    let mut value = serde_json::to_value(spec).unwrap_or(Value::Null);
    if let Some(nodes) = value.get_mut("nodes").and_then(Value::as_object_mut) {
        for tap in taps {
            if let Some(node) = nodes.get_mut(&tap.node).and_then(Value::as_object_mut) {
                let decl = if tap.record {
                    serde_json::json!({"name": tap.name, "record": true})
                } else {
                    Value::String(tap.name.clone())
                };
                node.insert("tap".into(), decl);
            }
        }
    }
    if let Some(obj) = value.as_object_mut()
        && *settings != LiveSettings::default()
    {
        obj.insert("live".into(), serde_json::to_value(settings).unwrap_or(Value::Null));
    }
    serde_json::to_string(&value).unwrap_or_default()
}

/// A chain from a viewer's ops (pipeline nodes as JSON, in order, as a view's processing carries
/// them) over `channels` channels: checked as a device's chain is (live ops only), its output the
/// tap `view`.
pub fn chain_of_ops(ops: &[String], channels: usize, block_ms: f64) -> Result<LiveChain, Vec<Refusal>> {
    let spec = spec_of_ops(ops, block_ms).map_err(|e| vec![Refusal::whole(e)])?;
    check_live(&spec, channels)
}

/// A live spec (JSON) of `ops` (pipeline nodes in JSON, in order) after the source, the last one
/// tapped as `view`: a view's processing sent to a device as its chain.
pub fn spec_of_ops(ops: &[String], block_ms: f64) -> Result<String, String> {
    let mut nodes = serde_json::Map::new();
    nodes.insert("in".into(), serde_json::json!({"op": "read"}));
    let mut edges = Vec::new();
    let mut last = "in".to_string();
    for (i, op) in ops.iter().enumerate() {
        let mut node: Value = serde_json::from_str(op).map_err(|e| format!("op {i}: not a pipeline node: {e}"))?;
        let id = format!("op{i}");
        if i + 1 == ops.len()
            && let Some(obj) = node.as_object_mut()
        {
            obj.insert("tap".into(), Value::String("view".into()));
        }
        nodes.insert(id.clone(), node);
        edges.push(serde_json::json!([last, id]));
        last = id;
    }
    Ok(serde_json::json!({"dspk_pipeline": crate::SPEC_VERSION, "nodes": nodes, "edges": edges, "live": {"block_ms": block_ms}}).to_string())
}

/// `spec_json` with one parameter of one node set to `value_json` (a parameter changed while
/// running). The op itself and its tap cannot be changed this way.
pub fn with_parameter(spec_json: &str, node: &str, parameter: &str, value_json: &str) -> Result<String, String> {
    if matches!(parameter, "op" | "tap") {
        return Err(format!("{node}.{parameter}: the op and its tap are the chain's shape: configure a new chain"));
    }
    let mut spec: Value = serde_json::from_str(spec_json).map_err(|e| e.to_string())?;
    let value: Value =
        serde_json::from_str(value_json).map_err(|e| format!("{node}.{parameter}: the value is not JSON: {e}"))?;
    let target = spec
        .get_mut("nodes")
        .and_then(|n| n.get_mut(node))
        .and_then(Value::as_object_mut)
        .ok_or_else(|| format!("no node {node}"))?;
    if !target.contains_key(parameter) && target.get("op").and_then(Value::as_str) == Some("read") {
        return Err(format!("{node}: the read's settings are the source's"));
    }
    target.insert(parameter.into(), value);
    Ok(spec.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(nodes: &str, edges: &str) -> String {
        format!(
            r#"{{"dspk_pipeline": 1, "nodes": {{{nodes}}}, "edges": [{edges}], "live": {{"source": "gen", "block_ms": 5}}}}"#
        )
    }

    #[test]
    fn a_closed_loop_needs_crossings_and_keeps_its_actuator() {
        let with = r#"{"dspk_pipeline": 1, "nodes": {"in": {"op": "read"}, "det": {"op": "crossings", "level": -50, "direction": "falling", "tap": "events"}},
            "edges": [["in", "det"]], "live": {"source": "gen", "actuate": {"actuator": "log"}}}"#;
        let chain = check_live(with, 4).unwrap();
        assert_eq!(chain.actuate.as_deref(), Some("log"));
        assert_eq!(check_live(&chain.spec_json, 4).unwrap().actuate.as_deref(), Some("log"), "kept in the spec");
        let without = r#"{"dspk_pipeline": 1, "nodes": {"in": {"op": "read"}, "hp": {"op": "car", "tap": "x"}},
            "edges": [["in", "hp"]], "live": {"actuate": {"actuator": "log"}}}"#;
        let refused = check_live(without, 4).unwrap_err();
        assert!(refused.iter().any(|r| r.reason.contains("crossings")), "{refused:?}");
    }

    #[test]
    fn a_causal_chain_with_taps() {
        let text = spec(
            r#""in": {"op": "read"}, "hp": {"op": "iir", "band": "highpass", "cutoff": [300], "mode": "forward", "tap": "filtered"},
               "ref": {"op": "car"}, "det": {"op": "crossings", "level": -50, "direction": "falling", "tap": "events"},
               "out": {"op": "write", "path": "events.csv", "format": "events"}"#,
            r#"["in", "hp"], ["hp", "ref"], ["ref", "det"], ["det", "out"]"#,
        );
        let chain = check_live(&text, 4).unwrap();
        assert_eq!(chain.source.as_deref(), Some("gen"));
        assert_eq!(chain.block_ms, 5.0);
        assert_eq!(chain.taps.len(), 2);
        assert_eq!((chain.taps[0].name.as_str(), chain.taps[0].kind), ("filtered", LiveTapKind::Samples));
        assert_eq!((chain.taps[1].kind, chain.taps[1].record), (LiveTapKind::Events, true));
        // The canonical JSON parses back to the same chain
        let again = check_live(&chain.spec_json, 4).unwrap();
        assert_eq!(again.taps, chain.taps);
    }

    #[test]
    fn refuses_every_node_that_needs_the_future_and_says_why() {
        let text = spec(
            r#""in": {"op": "read"}, "bp": {"op": "iir", "band": "bandpass", "cutoff": [300, 3000]},
               "med": {"op": "median", "width": 5}, "w": {"op": "whiten"}"#,
            r#"["in", "bp"], ["bp", "med"], ["med", "w"]"#,
        );
        let refusals = check_live(&text, 4).unwrap_err();
        let nodes: Vec<&str> = refusals.iter().map(|r| r.node.as_str()).collect();
        // The median runs live (carried history, a delay); the zero-phase filter and the fit do not
        assert_eq!(nodes, vec!["bp", "w"]);
        assert!(refusals[0].reason.contains("mode = \"forward\""));
    }

    #[test]
    fn refuses_branches_paths_and_unknown_taps() {
        let text = spec(
            r#""in": {"op": "read", "path": "x.bin"}, "a": {"op": "car"}, "b": {"op": "cmr", "tap": "b"}"#,
            r#"["in", "a"], ["in", "b"]"#,
        );
        let refusals = check_live(&text, 4).unwrap_err();
        assert!(refusals.iter().any(|r| r.reason.contains("branches")));
        assert!(refusals.iter().any(|r| r.node == "in" && r.reason.contains("no path")));
    }

    #[test]
    fn leading_remap_selects_channels() {
        let text = spec(
            r#""in": {"op": "read"}, "m": {"op": "remap", "pairs": [{"from": 3, "to": 0}, {"from": 1, "to": 1}]}, "s": {"op": "scale", "alpha": 2, "tap": "x2"}"#,
            r#"["in", "m"], ["m", "s"]"#,
        );
        let chain = check_live(&text, 4).unwrap();
        assert_eq!(chain.input_channels, vec![3, 1]);
        assert_eq!(chain.taps[0].channels, 2);
    }

    #[test]
    fn viewer_ops_and_parameters() {
        let ops = vec![
            r#"{"op": "iir", "band": "highpass", "cutoff": [5], "mode": "forward"}"#.to_string(),
            r#"{"op": "rectify"}"#.to_string(),
        ];
        let chain = chain_of_ops(&ops, 3, 10.0).unwrap();
        assert_eq!(chain.taps.len(), 1);
        assert_eq!(chain.taps[0].name, "view");
        let zero_phase = vec![r#"{"op": "iir", "band": "highpass", "cutoff": [5]}"#.to_string()];
        assert!(chain_of_ops(&zero_phase, 3, 10.0).is_err(), "only live ops on a live view");

        let changed = with_parameter(&chain.spec_json, "op1", "nonexistent", "1").unwrap();
        assert!(check_live(&changed, 3).is_err(), "unknown fields are refused by the spec");
        let changed = with_parameter(&chain.spec_json, "op0", "cutoff", "[20]").unwrap();
        assert!(check_live(&changed, 3).is_ok());
        assert!(with_parameter(&chain.spec_json, "op0", "op", "\"car\"").is_err());
    }
}
