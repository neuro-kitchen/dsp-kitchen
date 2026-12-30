//! dsp-kitchen's operations as kitchen's catalog ([`kitchen_contract::Catalog`]), for kitchen's
//! Pipeline workspace, the core's `ops` and whoever checks an edit: every op of
//! [`dspk_pipeline::ops`] with its parameters as [`ParamSpec`]s (named as [`crate::kitchen`]
//! flattens them, with their ranges and units), its presets, the node a new one starts from, and
//! the scripts and recipes given as ops of their own (`script:<path>`, `recipe:<name>`).
//!
//! Every dspk op takes a signal and gives one (port `signal`). Sources, views and writes are not
//! ops in kitchen's pipeline (they are its sources and outputs).

use std::collections::BTreeMap;

use dspk_pipeline::ops::{Limits, families, flow_call, limits, presets, template as built_in};
use dspk_pipeline::script_info::ScriptInfo;
use dspk_pipeline::{Band, Design, Direction, Edge as EdgeMode, Mode, Node, Start};
use kitchen_contract::{Catalog, OpSource, OpSpec, OpVersion, ParamKind, ParamSpec, ParamValue, PortSpec, Type};
use schemars::JsonSchema;
use serde_json::Value;

use crate::kitchen::{RECIPE_PREFIX, SCRIPT_PREFIX, SIGNAL, op_params, recipe_param, script_path, with_params};
use crate::recipe::RecipeDoc;

/// The family the Code workspace's scripts are listed under.
pub const SCRIPTS_FAMILY: &str = "Your scripts";

/// The port types dsp-kitchen declares.
pub fn types() -> Vec<Type> {
    ["signal", "events", "table", "sorting"].map(Type::new).to_vec()
}

/// The family recipes are listed under.
pub const RECIPES_FAMILY: &str = "Recipes";

/// Every op, with the usable scripts among `scripts` and the `recipes` as ops of their own.
pub fn kitchen_catalog(scripts: &[ScriptInfo], recipes: &[RecipeDoc]) -> Catalog {
    let mut out = Catalog::new(types());
    for family in families() {
        for item in &family.items {
            let Ok(node) = serde_json::from_value::<Node>(item.node.clone()) else { continue };
            let (id, _) = op_params(&node);
            let spec = signal_op(&id, item.title, family.name, item.hint, &node);
            if let Err(e) = out.add(spec) {
                tracing::warn!("catalog: {e}");
            }
        }
    }
    for s in scripts.iter().filter(|s| s.usable()) {
        if let Err(e) = out.add(script_op(s)) {
            tracing::warn!("catalog: {e}");
        }
    }
    for r in recipes {
        if let Err(e) = out.add(recipe_op(r)) {
            tracing::warn!("catalog: {e}");
        }
    }
    out
}

/// A script as one op (`script:<path>`), versioned by its content: an edited script is another op.
pub fn script_op(s: &ScriptInfo) -> OpSpec {
    let mut spec = OpSpec::new(format!("{SCRIPT_PREFIX}{}", s.path.display()), s.title.clone())
        .family(SCRIPTS_FAMILY)
        .summary(s.summary.clone())
        .input(PortSpec::new(SIGNAL, SIGNAL))
        .output(PortSpec::new(SIGNAL, SIGNAL));
    spec.source = OpSource::Script { path: s.path.clone(), language: s.language, hash: s.hash.clone() };
    for p in &s.params {
        spec = spec.param(p.clone());
    }
    spec
}

/// A recipe as one op (`recipe:<name>`): its values a use may override, `<op>__<key>` (the
/// exposed ones, or every one), as parameters. Lists are not parameters (kitchen's are single
/// values): a use keeps the recipe's, or its own from the app's recipe editor.
pub fn recipe_op(r: &RecipeDoc) -> OpSpec {
    let summary = if r.description.is_empty() { r.labels.join(", ") } else { r.description.clone() };
    let mut spec = OpSpec::new(format!("{RECIPE_PREFIX}{}", r.name), r.name.clone())
        .family(RECIPES_FAMILY)
        .summary(summary)
        .version(r.version.max(1))
        .input(PortSpec::new(SIGNAL, SIGNAL))
        .output(PortSpec::new(SIGNAL, SIGNAL));
    for op in &r.ops {
        let Ok(Value::Object(fields)) = serde_json::to_value(&op.node) else { continue };
        let op_name = dspk_pipeline::chain::op_name(&op.node);
        for (k, v) in fields.iter().filter(|(k, _)| !matches!(k.as_str(), "op" | "version")) {
            let key = format!("{}.{k}", op.id);
            if !r.exposed.is_empty() && !r.exposed.contains(&key) {
                continue;
            }
            let single = v.is_number() || v.is_boolean() || v.is_string();
            if let Some(value) = single.then(|| ParamValue::from_json(v)).flatten() {
                spec = spec.param(param_spec(&recipe_param(&key), limits(&op_name, k), value));
            }
        }
    }
    spec
}

/// The node a new `op` starts from: the catalog's, a script's with its defaults (`scripts`).
pub fn template(op: &str, scripts: &[ScriptInfo]) -> Option<Node> {
    if let Some(path) = script_path(op) {
        let params = scripts
            .iter()
            .find(|s| s.path == path)
            .map(|s| s.params.iter().map(|p| (p.name.clone(), p.default.to_json())).collect())
            .unwrap_or_default();
        return Some(Node::Script { path, params });
    }
    built_in(op)
}

/// The presets of `op`, as kitchen's parameters.
pub fn kitchen_presets(op: &str) -> Vec<(String, BTreeMap<String, ParamValue>)> {
    let Some(node) = template(op, &[]) else { return Vec::new() };
    presets(&node)
        .into_iter()
        .filter_map(|(name, v)| {
            let n: Node = serde_json::from_value(v).ok()?;
            Some((name.to_string(), op_params(&n).1))
        })
        .collect()
}

/// How a card of `op` with `params` reads as a call (`.bandpass(300.0, 6000.0)`), as dsp-kitchen's
/// own cards say it. `None`: a recipe (its title says it) or an op this app does not have.
pub fn call_line(op: &str, params: &BTreeMap<String, ParamValue>) -> Option<String> {
    let node = with_params(&template(op, &[])?, params).ok()?;
    Some(flow_call(&node))
}

/// `node`'s op as a spec: its newest version and the ones before it, a signal in and out, one parameter per flattened value.
fn signal_op(id: &str, title: &str, family: &str, summary: &str, node: &Node) -> OpSpec {
    let mut spec = OpSpec::new(id, title)
        .family(family)
        .summary(summary)
        .version(node.newest())
        .input(PortSpec::new(SIGNAL, SIGNAL))
        .output(PortSpec::new(SIGNAL, SIGNAL));
    if node.versions().len() > 1 {
        spec = spec.versions(node.versions().iter().map(|v| OpVersion::new(v.version, v.changed)));
    }
    for (name, value) in op_params(node).1 {
        spec = spec.param(param_spec(&name, limits(id, &name), value));
    }
    spec
}

/// `node`'s parameters checked against what each may be, whatever set them: a sentence for each
/// that is not.
pub fn check_node(node: &Node) -> Result<(), String> {
    if matches!(node, Node::Script { .. }) {
        return Ok(());
    }
    let (op, params) = op_params(node);
    let problems: Vec<String> = params
        .iter()
        .filter_map(|(name, value)| param_spec(name, limits(&op, name), value.clone()).check(value).err())
        .collect();
    if problems.is_empty() { Ok(()) } else { Err(format!("{op}: {}", problems.join("; "))) }
}

/// The parameter `name` with its default `value`: a choice where the spec has one, and what it may
/// be.
fn param_spec(name: &str, limits: Limits, value: ParamValue) -> ParamSpec {
    let hint = limits.hint.to_string();
    if let Some(options) = choices(name) {
        return ParamSpec { name: name.into(), kind: ParamKind::Choice { options }, default: value, hint };
    }
    let kind = match &value {
        ParamValue::Number(_) => {
            ParamKind::Number { min: limits.min, max: limits.max, unit: limits.unit.map(str::to_string) }
        }
        ParamValue::Integer(_) => {
            ParamKind::Integer { min: limits.min.map(|m| m.ceil() as i64), max: limits.max.map(|m| m as i64) }
        }
        ParamValue::Switch(_) => ParamKind::Switch,
        ParamValue::Text(_) => ParamKind::Text,
    };
    ParamSpec { name: name.into(), kind, default: value, hint }
}

/// The options of a field the spec types as a choice.
fn choices(name: &str) -> Option<Vec<String>> {
    // A recipe's `<op>__<key>` is the key's choice
    let name = name.split_once("__").map_or(name, |(_, k)| k);
    Some(match name {
        "band" => options::<Band>(),
        "design" => options::<Design>(),
        "mode" => options::<Mode>(),
        "start" => options::<Start>(),
        "edge" => options::<EdgeMode>(),
        "direction" => options::<Direction>(),
        _ => return None,
    })
}

/// The names a unit-variant enum serializes to, from its schema (`enum`, or `oneOf` of `const`s
/// when the variants carry docs).
fn options<T: JsonSchema>() -> Vec<String> {
    let schema = serde_json::to_value(schemars::schema_for!(T)).unwrap_or(Value::Null);
    let strings = |v: &Value| v.as_str().map(str::to_string);
    if let Some(e) = schema["enum"].as_array() {
        return e.iter().filter_map(strings).collect();
    }
    schema["oneOf"]
        .as_array()
        .into_iter()
        .flatten()
        .flat_map(|s| {
            s.get("const")
                .and_then(strings)
                .into_iter()
                .chain(s["enum"].as_array().into_iter().flatten().filter_map(strings))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn every_op_is_in_kitchens_catalog_with_its_parameters() {
        let script = ScriptInfo {
            path: PathBuf::from("/scripts/clip.py"),
            language: kitchen_contract::Language::Python,
            hash: "sha256:ab".into(),
            title: "Clip".into(),
            summary: "Limits the values".into(),
            params: vec![ParamSpec::number("limit", 3.0)],
            problems: Vec::new(),
        };
        let recipes = crate::recipe::builtin();
        let c = kitchen_catalog(std::slice::from_ref(&script), &recipes);
        let r = c.get(&format!("recipe:{}", recipes[0].name)).expect("a built-in recipe");
        assert_eq!(r.family, RECIPES_FAMILY);
        // A card's call line follows its values
        let mut band = BTreeMap::new();
        band.insert("low_hz".to_string(), ParamValue::Number(250.0));
        assert!(call_line("iir", &band).is_some_and(|l| l.contains("250")), "{:?}", call_line("iir", &band));
        assert!(call_line(&format!("recipe:{}", recipes[0].name), &BTreeMap::new()).is_none());
        assert!(r.params.iter().all(|p| p.name.contains("__")), "{:?}", r.params);
        let iir = c.get("iir").expect("iir");
        assert_eq!(iir.family, "Filter");
        assert_eq!(iir.version, template("iir", &[]).unwrap().version());
        let band = iir.params.iter().find(|p| p.name == "band").unwrap();
        assert!(matches!(&band.kind, ParamKind::Choice { options } if options.contains(&"bandstop".to_string())));
        assert!(iir.params.iter().any(|p| p.name == "low_hz"));
        assert!(c.get("remap").is_some() && c.get("car").is_some() && c.get("crossings").is_some());
        let s = c.get("script:/scripts/clip.py").expect("the script");
        assert_eq!((s.family.as_str(), s.params[0].name.as_str()), (SCRIPTS_FAMILY, "limit"));
        assert!(matches!(&s.source, OpSource::Script { path, .. } if *path == script.path));
        assert_eq!(s.version_key(), script.hash, "an edited script is another op");

        let t = template("script:/scripts/clip.py", &[script]).unwrap();
        assert_eq!(serde_json::to_value(t).unwrap()["params"]["limit"], 3.0);
        let presets = kitchen_presets("iir");
        assert!(presets.iter().any(|(n, p)| n.starts_with("EMG") && p["high_hz"] == ParamValue::Number(450.0)));
    }

    #[test]
    fn a_parameter_out_of_range_is_said() {
        let c = kitchen_catalog(&[], &[]);
        let order = c.get("iir").unwrap().params.iter().find(|p| p.name == "order").unwrap();
        assert_eq!(order.check(&ParamValue::Integer(0)).unwrap_err(), "order is at least 1 (got 0)");
        let node = |json: &str| serde_json::from_str::<Node>(json).unwrap();
        // A high-pass's one cutoff is checked as a band's two are
        let low = node(r#"{"op":"iir","band":"highpass","cutoff":[-5.0]}"#);
        assert_eq!(check_node(&low).unwrap_err(), "iir: cutoff_hz is at least 0.001 (got -5)");
        assert!(check_node(&node(r#"{"op":"notch","freq":60.0,"q":30.0}"#)).is_ok());
    }

    /// Every operation the menu lists can be put on the canvas: its id finds its template and
    /// its default parameters apply (an op that cannot is dropped from the session's graph, so
    /// clicking it in the menu would do nothing).
    #[test]
    fn every_listed_operation_can_be_added() {
        let c = kitchen_catalog(&[], &[]);
        let broken: Vec<String> = c
            .all()
            .filter(|s| !s.id.starts_with(RECIPE_PREFIX) && !s.id.starts_with(SCRIPT_PREFIX))
            .filter_map(|s| {
                let Some(node) = template(&s.id, &[]) else { return Some(format!("{}: no template", s.id)) };
                if op_params(&node).0 != s.id {
                    return Some(format!("{}: template is {}", s.id, op_params(&node).0));
                }
                let defaults: BTreeMap<String, ParamValue> =
                    s.params.iter().map(|p| (p.name.clone(), p.default.clone())).collect();
                with_params(&node, &defaults).err().map(|e| format!("{}: {e}", s.id))
            })
            .collect();
        assert!(broken.is_empty(), "{broken:#?}");
    }
}
