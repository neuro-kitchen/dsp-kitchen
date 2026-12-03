//! A sorter's parameters as command-line flags, from its JSON Schema: every leaf of the parameter
//! object is a flag (`th_universal` → `--th-universal`; a nested group's fields joined to it:
//! `drift.nblocks` → `--drift-nblocks`), its help the field's documentation, its default the
//! sorter's. Values are read by the leaf's type: numbers, integers, `true` / `false`, text (one of
//! the choices for an enumeration), comma-separated lists, `none` for an empty option.

use serde_json::{Map, Value};

/// What a leaf holds.
#[derive(Debug, Clone, PartialEq)]
pub enum Kind {
    Number,
    Integer,
    Bool,
    Text,
    List(Box<Kind>),
}

/// One parameter leaf.
#[derive(Debug, Clone, PartialEq)]
pub struct Leaf {
    /// Field path in the parameter object.
    pub path: Vec<String>,
    /// Its id (`drift_nblocks`) and flag (`--drift-nblocks`).
    pub id: String,
    pub flag: String,
    pub help: String,
    pub kind: Kind,
    /// An option: `none` empties it.
    pub nullable: bool,
    pub choices: Vec<String>,
    /// The sorter's default (JSON).
    pub default: Value,
}

/// The leaves of `schema` (a schemars document), with their defaults from `defaults`.
pub fn leaves(schema: &Value, defaults: &Value) -> Vec<Leaf> {
    let defs = schema.get("$defs").cloned().unwrap_or(Value::Object(Map::new()));
    let mut out = Vec::new();
    walk(schema, &defs, defaults, &mut Vec::new(), &mut out);
    out
}

fn resolve<'a>(node: &'a Value, defs: &'a Value) -> &'a Value {
    match node.get("$ref").and_then(Value::as_str).and_then(|r| r.rsplit('/').next()) {
        Some(name) => defs.get(name).unwrap_or(node),
        None => node,
    }
}

/// `(the node without its null alternative, nullable)`.
fn strip_null<'a>(node: &'a Value, defs: &'a Value) -> (&'a Value, bool) {
    if let Some(any) = node.get("anyOf").and_then(Value::as_array) {
        let non_null: Vec<&Value> =
            any.iter().filter(|v| v.get("type").and_then(Value::as_str) != Some("null")).collect();
        if non_null.len() == 1 && non_null.len() < any.len() {
            return (resolve(non_null[0], defs), true);
        }
    }
    (resolve(node, defs), false)
}

fn types(node: &Value) -> Vec<String> {
    match node.get("type") {
        Some(Value::String(t)) => vec![t.clone()],
        Some(Value::Array(a)) => a.iter().filter_map(Value::as_str).map(str::to_string).collect(),
        _ => Vec::new(),
    }
}

fn kind_of(node: &Value, defs: &Value) -> (Kind, Vec<String>) {
    let node = resolve(node, defs);
    let choices: Vec<String> = node
        .get("enum")
        .and_then(Value::as_array)
        .map(|a| a.iter().filter_map(Value::as_str).map(str::to_string).collect())
        .or_else(|| {
            node.get("oneOf").and_then(Value::as_array).map(|a| {
                a.iter()
                    .filter_map(|v| v.get("const").or_else(|| v.get("enum").and_then(|e| e.get(0))))
                    .filter_map(Value::as_str)
                    .map(str::to_string)
                    .collect()
            })
        })
        .unwrap_or_default();
    let t = types(node);
    let kind = if t.iter().any(|t| t == "array") {
        let items = node.get("items").map(|i| kind_of(i, defs).0).unwrap_or(Kind::Text);
        Kind::List(Box::new(items))
    } else if t.iter().any(|t| t == "integer") {
        Kind::Integer
    } else if t.iter().any(|t| t == "number") {
        Kind::Number
    } else if t.iter().any(|t| t == "boolean") {
        Kind::Bool
    } else {
        Kind::Text
    };
    (kind, choices)
}

fn walk(node: &Value, defs: &Value, defaults: &Value, path: &mut Vec<String>, out: &mut Vec<Leaf>) {
    let node = resolve(node, defs);
    let Some(props) = node.get("properties").and_then(Value::as_object) else { return };
    for (name, field) in props {
        path.push(name.clone());
        let (inner, nullable) = strip_null(field, defs);
        let is_group = inner.get("properties").is_some() && types(inner).iter().all(|t| t == "object");
        let default = defaults.get(name).cloned().unwrap_or(Value::Null);
        if is_group && !nullable {
            walk(inner, defs, &default, path, out);
        } else {
            let id = path.join("_");
            let (kind, choices) = kind_of(inner, defs);
            let help = field
                .get("description")
                .or_else(|| inner.get("description"))
                .and_then(Value::as_str)
                .unwrap_or_default()
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ");
            out.push(Leaf {
                path: path.clone(),
                flag: format!("--{}", id.replace('_', "-")),
                id,
                help,
                kind,
                nullable: nullable || types(inner).iter().any(|t| t == "null"),
                choices,
                default,
            });
        }
        path.pop();
    }
}

fn scalar(kind: &Kind, text: &str) -> Result<Value, String> {
    let t = text.trim();
    match kind {
        Kind::Number => t.parse::<f64>().map(Value::from).map_err(|_| format!("`{t}` is not a number")),
        Kind::Integer => t
            .parse::<i64>()
            .map(Value::from)
            .or_else(|_| t.parse::<u64>().map(Value::from))
            .map_err(|_| format!("`{t}` is not an integer")),
        Kind::Bool => match t {
            "true" | "1" | "yes" => Ok(Value::Bool(true)),
            "false" | "0" | "no" => Ok(Value::Bool(false)),
            _ => Err(format!("`{t}` is not true or false")),
        },
        Kind::Text => Ok(Value::String(t.to_string())),
        Kind::List(item) => t.split(',').filter(|s| !s.trim().is_empty()).map(|s| scalar(item, s)).collect(),
    }
}

/// `text` as `leaf`'s value.
///
/// # Errors
///
/// When `text` is not one.
pub fn value(leaf: &Leaf, text: &str) -> Result<Value, String> {
    if leaf.nullable && text.trim().eq_ignore_ascii_case("none") {
        return Ok(Value::Null);
    }
    if !leaf.choices.is_empty() && !leaf.choices.iter().any(|c| c == text.trim()) {
        return Err(format!("`{}` is not one of {}", text.trim(), leaf.choices.join(", ")));
    }
    scalar(&leaf.kind, text).map_err(|e| format!("{}: {e}", leaf.flag))
}

/// Sets `v` at `leaf`'s path of the parameter object `params`.
pub fn set(params: &mut Value, leaf: &Leaf, v: Value) {
    let mut node = params;
    for (i, key) in leaf.path.iter().enumerate() {
        if !node.is_object() {
            *node = Value::Object(Map::new());
        }
        let map = node.as_object_mut().expect("an object");
        if i + 1 == leaf.path.len() {
            map.insert(key.clone(), v);
            return;
        }
        node = map.entry(key.clone()).or_insert_with(|| Value::Object(Map::new()));
    }
}

/// The default as text (lists joined by commas, `none` for an empty option).
pub fn default_text(leaf: &Leaf) -> String {
    match &leaf.default {
        Value::Null => {
            if leaf.nullable {
                "none".into()
            } else {
                String::new()
            }
        }
        Value::String(s) => s.clone(),
        Value::Array(a) => {
            a.iter().map(|e| e.as_str().map_or_else(|| e.to_string(), str::to_string)).collect::<Vec<_>>().join(",")
        }
        other => other.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nested_groups_options_and_lists_become_flags() {
        let schema = serde_json::json!({
            "type": "object",
            "properties": {
                "th_universal": {"type": "number", "description": "Detection\\n threshold"},
                "bandpass_high_hz": {"type": ["number", "null"]},
                "th_single_ch": {"type": "array", "items": {"type": "number"}},
                "drift": {"$ref": "#/$defs/Drift"},
                "clustering": {"type": "string", "enum": ["kmeans", "emeans"]}
            },
            "$defs": {"Drift": {"type": "object", "properties": {"nblocks": {"type": "integer", "format": "uint"}}}}
        });
        let defaults = serde_json::json!({"th_universal": 9.0, "bandpass_high_hz": null, "th_single_ch": [6.0, 9.0],
            "drift": {"nblocks": 1}, "clustering": "emeans"});
        let l = leaves(&schema, &defaults);
        let flags: Vec<&str> = l.iter().map(|l| l.flag.as_str()).collect();
        assert_eq!(
            flags,
            ["--th-universal", "--bandpass-high-hz", "--th-single-ch", "--drift-nblocks", "--clustering"]
        );
        let mut params = serde_json::json!({});
        let nb = l.iter().find(|l| l.id == "drift_nblocks").unwrap();
        set(&mut params, nb, value(nb, "3").unwrap());
        let hi = l.iter().find(|l| l.id == "bandpass_high_hz").unwrap();
        set(&mut params, hi, value(hi, "none").unwrap());
        let ch = l.iter().find(|l| l.id == "th_single_ch").unwrap();
        set(&mut params, ch, value(ch, "5,7.5").unwrap());
        assert_eq!(
            params,
            serde_json::json!({"drift": {"nblocks": 3}, "bandpass_high_hz": null, "th_single_ch": [5.0, 7.5]})
        );
        let cl = l.iter().find(|l| l.id == "clustering").unwrap();
        assert!(value(cl, "dbscan").is_err());
        assert_eq!(default_text(ch), "6.0,9.0");
    }
}
