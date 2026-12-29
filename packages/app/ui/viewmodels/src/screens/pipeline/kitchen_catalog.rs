//! dsp-kitchen's operations as kitchen's catalog ([`kitchen_contract::Catalog`]), for kitchen's
//! Pipeline workspace (plan 56, P2): every op of [`catalog`] with its parameters as
//! [`ParamSpec`]s (named as [`dspk_session::kitchen`] flattens them), its presets, the node a new
//! one starts from, and the scripts of the Code workspace as ops of their own (`script:<path>`).
//!
//! Every dspk op takes a signal and gives one (port `signal`). Sources, views and writes are not
//! ops in kitchen's pipeline (they are its sources and outputs).

use std::collections::BTreeMap;

use dspk_pipeline::script_info::ScriptInfo;
use dspk_pipeline::{Band, Design, Direction, Edge as EdgeMode, Mode, Node, Start};
use dspk_session::kitchen::{RECIPE_PREFIX, SCRIPT_PREFIX, SIGNAL, op_params, recipe_param, script_path, with_params};
use dspk_session::recipe::RecipeDoc;
use kitchen_contract::{Catalog, OpSource, OpSpec, ParamKind, ParamSpec, ParamValue, PortSpec, Type};
use schemars::JsonSchema;
use serde_json::{Value, json};

use super::catalog::{Template, catalog, flow_call, presets};
use super::node_params::{OpLinks, op_links};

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
    for cat in catalog() {
        for item in &cat.items {
            let node = match &item.template {
                Template::Op(v) if v["op"] != "script" => serde_json::from_value::<Node>(v.clone()).ok(),
                Template::Remap => Some(remap()),
                _ => None,
            };
            let Some(node) = node else { continue };
            let (id, _) = op_params(&node);
            let spec = signal_op(&id, item.label, cat.name, item.hint, &node);
            if let Err(e) = out.add(spec) {
                tracing::warn!("catalog: {e}");
            }
        }
    }
    for s in scripts.iter().filter(|s| s.usable()) {
        let mut spec = OpSpec::new(format!("{SCRIPT_PREFIX}{}", s.path.display()), s.title.clone())
            .family(SCRIPTS_FAMILY)
            .summary(s.summary.clone())
            .input(PortSpec::new(SIGNAL, SIGNAL))
            .output(PortSpec::new(SIGNAL, SIGNAL));
        // Versioned by its content: an edited script is another op
        spec.source = OpSource::Script { path: s.path.clone(), language: s.language, hash: s.hash.clone() };
        for p in &s.params {
            spec = spec.param(p.clone());
        }
        if let Err(e) = out.add(spec) {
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
        for (k, v) in fields.iter().filter(|(k, _)| k.as_str() != "op") {
            let key = format!("{}.{k}", op.id);
            if !r.exposed.is_empty() && !r.exposed.contains(&key) {
                continue;
            }
            let key = recipe_param(&key);
            let single = v.is_number() || v.is_boolean() || v.is_string();
            if let Some(value) = single.then(|| ParamValue::from_json(v)).flatten() {
                spec = spec.param(param_spec(&key, value));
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
    if op == "remap" {
        return Some(remap());
    }
    catalog().into_iter().flat_map(|c| c.items).find_map(|item| match item.template {
        Template::Op(v) if v["op"] == op => serde_json::from_value(v).ok(),
        _ => None,
    })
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

/// Where `op` is explained and written.
pub fn help(op: &str) -> Option<OpLinks> {
    template(op, &[]).map(|n| op_links(&n))
}

/// A channel map with no pairs yet (the host fills every channel of the input).
fn remap() -> Node {
    serde_json::from_value(json!({"op": "remap", "pairs": []})).expect("an empty channel map")
}

/// `node`'s op as a spec: its version, a signal in and out, one parameter per flattened value.
fn signal_op(id: &str, title: &str, family: &str, summary: &str, node: &Node) -> OpSpec {
    let mut spec = OpSpec::new(id, title)
        .family(family)
        .summary(summary)
        .version(node.version())
        .input(PortSpec::new(SIGNAL, SIGNAL))
        .output(PortSpec::new(SIGNAL, SIGNAL));
    for (name, value) in op_params(node).1 {
        spec = spec.param(param_spec(&name, value));
    }
    spec
}

/// The parameter `name` with its default `value`: a choice where the spec has one, a unit where
/// the name says it.
fn param_spec(name: &str, value: ParamValue) -> ParamSpec {
    if let Some(options) = choices(name) {
        return ParamSpec {
            name: name.into(),
            kind: ParamKind::Choice { options },
            default: value,
            hint: String::new(),
        };
    }
    let unit = [("_hz", "Hz"), ("_ms", "ms"), ("_s", "s"), ("_samples", "samples")]
        .into_iter()
        .find(|(suffix, _)| name.ends_with(suffix))
        .map(|(_, u)| u.to_string());
    let kind = match &value {
        ParamValue::Number(_) => ParamKind::Number { min: None, max: None, unit },
        ParamValue::Integer(_) => ParamKind::Integer { min: None, max: None },
        ParamValue::Switch(_) => ParamKind::Switch,
        ParamValue::Text(_) => ParamKind::Text,
    };
    ParamSpec { name: name.into(), kind, default: value, hint: String::new() }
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
        let recipes = dspk_session::recipe::builtin();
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
        assert!(help("notch").unwrap().docs.ends_with("#notch"));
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
