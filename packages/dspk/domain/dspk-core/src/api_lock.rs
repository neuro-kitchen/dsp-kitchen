//! The released description of a core's calls and documents, held by a test ([`holds`]): names stay,
//! and schemas only grow. What a program wrote against one version sends is still taken by the
//! next, and what it reads in an answer is still there.
//!
//! The core and every plug keep theirs beside their `Cargo.toml`:
//!
//! ```ignore
//! let file = Path::new(env!("CARGO_MANIFEST_DIR")).join("api.lock.json");
//! dspk_core::api_lock::holds(&file, &plug.methods(), &kinds);
//! ```

use std::collections::BTreeSet;
use std::path::Path;

use kitchen_client::{DocKind, Method};
use serde_json::{Map, Value, json};

/// Set to add what is new to the file.
const UPDATE: &str = "UPDATE_API_LOCK";

const RULE: &str = "A released call, its fields and its values stay as they were. Add beside them: a field that may be \
                    left out, a new value, a new call. Until 0.1.0 is out a call may still change: then remove the \
                    file, run this test once and commit what it writes";

/// What a schema is described by for people, not what it takes.
const WORDS: [&str; 6] = ["$schema", "title", "description", "default", "examples", "format"];

/// Checks `methods` and `kinds` against the committed `file`. One that is not there is written (not
/// in CI); `UPDATE_API_LOCK=1` adds what is new.
///
/// # Panics
///
/// With what is broken and what to do.
pub fn holds(file: &Path, methods: &[Method], kinds: &[DocKind]) {
    let now = described(methods, kinds);
    let write = || std::fs::write(file, format!("{now:#}\n")).unwrap_or_else(|e| panic!("{}: {e}", file.display()));
    if !file.exists() {
        assert!(std::env::var_os("CI").is_none(), "{} is not committed: run this test once", file.display());
        return write();
    }
    let text = std::fs::read_to_string(file).unwrap_or_else(|e| panic!("{}: {e}", file.display()));
    let locked: Value = serde_json::from_str(&text).unwrap_or_else(|e| panic!("{}: {e}", file.display()));
    let broken = broken(&locked, &now);
    assert!(broken.is_empty(), "{}:\n  {}\n{RULE}", file.display(), broken.join("\n  "));
    if std::env::var_os(UPDATE).is_some() {
        write();
    }
}

/// `methods` and `kinds` as the file has them: by name, without the words for people.
fn described(methods: &[Method], kinds: &[DocKind]) -> Value {
    let calls = methods.iter().map(|m| {
        let (takes, gives) = (plain(&m.takes), plain(&m.gives));
        (m.name.clone(), json!({ "changes": m.changes, "starts_run": m.starts_run, "takes": takes, "gives": gives }))
    });
    let kinds = kinds.iter().map(|k| (k.kind.clone(), json!({ "edit": plain(&k.edit), "body": plain(&k.body) })));
    json!({ "calls": calls.collect::<Map<_, _>>(), "documents": kinds.collect::<Map<_, _>>() })
}

/// `schema` without [`WORDS`].
fn plain(schema: &Value) -> Value {
    let Value::Object(schema) = schema else { return schema.clone() };
    let kept = schema.iter().filter(|(key, _)| !WORDS.contains(&key.as_str())).map(|(key, value)| {
        let value = match (key.as_str(), value) {
            ("properties" | "patternProperties" | "$defs", Value::Object(named)) => {
                Value::Object(named.iter().map(|(name, of)| (name.clone(), plain(of))).collect())
            }
            ("oneOf" | "anyOf" | "allOf" | "prefixItems", Value::Array(all)) => all.iter().map(plain).collect(),
            ("items" | "additionalProperties", of) => plain(of),
            _ => value.clone(),
        };
        (key.clone(), value)
    });
    Value::Object(kept.collect())
}

/// What of `locked` is not kept by `now`, one line each.
fn broken(locked: &Value, now: &Value) -> Vec<String> {
    let mut found = Vec::new();
    for (name, was) in locked["calls"].as_object().into_iter().flatten() {
        let Some(is) = now["calls"].get(name) else {
            found.push(format!("{name} was removed"));
            continue;
        };
        for says in ["changes", "starts_run"] {
            if was[says] != is[says] {
                found.push(format!("{name}: `{says}` was {} and is {}", was[says], is[says]));
            }
        }
        found.extend(Compare::new(&was["takes"], &is["takes"], true).run(&format!("{name} takes")));
        found.extend(Compare::new(&was["gives"], &is["gives"], false).run(&format!("{name} gives")));
    }
    for (kind, was) in locked["documents"].as_object().into_iter().flatten() {
        let Some(is) = now["documents"].get(kind) else {
            found.push(format!("the document {kind} was removed"));
            continue;
        };
        found.extend(Compare::new(&was["edit"], &is["edit"], true).run(&format!("{kind} edit")));
        found.extend(Compare::new(&was["body"], &is["body"], false).run(&format!("{kind} body")));
    }
    found
}

type Schema = Map<String, Value>;

/// Two versions of a schema, compared from their roots.
struct Compare<'a> {
    was: &'a Value,
    is: &'a Value,
    /// Whether callers write it (what they left out must stay optional), or read it (what they were
    /// given must stay there).
    written: bool,
    /// The pairs being compared, for schemas that name themselves.
    under_way: Vec<(Value, Value)>,
}

impl<'a> Compare<'a> {
    fn new(was: &'a Value, is: &'a Value, written: bool) -> Self {
        Self { was, is, written, under_way: Vec::new() }
    }

    fn run(mut self, at: &str) -> Vec<String> {
        let (was, is) = (self.was, self.is);
        self.schemas(at, was, is)
    }

    fn schemas(&mut self, at: &str, was: &Value, is: &Value) -> Vec<String> {
        if self.under_way.iter().any(|(a, b)| a == was && b == is) {
            return Vec::new();
        }
        self.under_way.push((was.clone(), is.clone()));
        let (before, now) = (choices(was, self.was), choices(is, self.is));
        let mut found = Vec::new();
        for was in &before {
            let name = name_of(was);
            // Several of one name only when nothing tells them apart: one that keeps all is enough
            let mut best: Option<Vec<String>> = None;
            for is in now.iter().filter(|is| name_of(is) == name) {
                let lost = self.choice(at, was, is);
                if best.as_ref().is_none_or(|best| lost.len() < best.len()) {
                    best = Some(lost);
                }
            }
            found.extend(best.unwrap_or_else(|| vec![format!("{at}: {name} was removed")]));
        }
        let null = |of: &[Schema]| of.iter().any(|s| s.get("type").is_some_and(|t| t == "null"));
        if !self.written && null(&now) && !null(&before) && !before.iter().any(|s| name_of(s) == "anything") {
            found.push(format!("{at} may be null now"));
        }
        self.under_way.pop();
        found
    }

    /// One choice of a schema and what it is now.
    fn choice(&mut self, at: &str, was: &Schema, is: &Schema) -> Vec<String> {
        let mut found = Vec::new();
        for named in ["properties", "patternProperties"] {
            for (name, was) in was.get(named).and_then(Value::as_object).into_iter().flatten() {
                match is.get(named).and_then(|all| all.get(name)) {
                    None => found.push(format!("{at}.{name} was removed")),
                    Some(is) => found.extend(self.schemas(&format!("{at}.{name}"), was, is)),
                }
            }
        }
        let (before, now) = (required(was), required(is));
        if self.written {
            found.extend(now.difference(&before).map(|name| format!("{at}.{name} must be given now")));
        } else {
            found.extend(before.difference(&now).map(|name| format!("{at}.{name} may be missing now")));
        }
        for of in ["items", "additionalProperties"] {
            let schema = |whole: &Schema| whole.get(of).filter(|s| s.is_object()).cloned();
            match (schema(was), schema(is)) {
                (Some(was), Some(is)) => found.extend(self.schemas(&format!("{at}[]"), &was, &is)),
                (None, None) => {}
                _ => found.push(format!("{at}: what it holds changed")),
            }
        }
        let places = |of: &Schema| of.get("prefixItems").and_then(Value::as_array).cloned().unwrap_or_default();
        let (before, now) = (places(was), places(is));
        if before.len() != now.len() {
            found.push(format!("{at} had {} places and has {}", before.len(), now.len()));
        }
        for (i, (was, is)) in before.iter().zip(&now).enumerate() {
            found.extend(self.schemas(&format!("{at}[{i}]"), was, is));
        }
        if self.written {
            found.extend(narrower(at, was, is));
        }
        found
    }
}

/// The bounds of `is` that refuse what `was` took.
fn narrower(at: &str, was: &Schema, is: &Schema) -> Vec<String> {
    let bound = |of: &Schema, name: &str| of.get(name).and_then(Value::as_f64);
    let least = ["minimum", "minItems", "minLength"].map(|name| (name, 1.0_f64));
    let most = ["maximum", "maxItems", "maxLength"].map(|name| (name, -1.0_f64));
    let tighter = least.into_iter().chain(most).filter(|(name, sign)| {
        bound(is, name).is_some_and(|is| bound(was, name).is_none_or(|was| is * sign > was * sign))
    });
    tighter.map(|(name, _)| format!("{at}: `{name}` takes less than it did")).collect()
}

fn required(schema: &Schema) -> BTreeSet<String> {
    let names = schema.get("required").and_then(Value::as_array).into_iter().flatten();
    names.filter_map(Value::as_str).map(str::to_string).collect()
}

/// What tells a choice of a schema from the others: its value, or its type with the fields that
/// have one value only (`command: take_version`).
fn name_of(schema: &Schema) -> String {
    if let Some(value) = schema.get("const") {
        return value.to_string();
    }
    let mut name = schema.get("type").and_then(Value::as_str).unwrap_or("anything").to_string();
    for (field, of) in schema.get("properties").and_then(Value::as_object).into_iter().flatten() {
        if let Some(value) = of.get("const") {
            name += &format!(" {field}={value}");
        }
    }
    name
}

/// The choices `schema` gives, each whole: its references followed (in `root`), an `enum` as its
/// values, `["string", "null"]` as two. One, itself, when it gives none.
fn choices(schema: &Value, root: &Value) -> Vec<Schema> {
    let mut whole = whole(schema, root);
    if let Some(Value::Array(values)) = whole.remove("enum") {
        return values.into_iter().map(only).collect();
    }
    if let Some(value) = whole.remove("const") {
        return vec![only(value)];
    }
    for several in ["oneOf", "anyOf"] {
        if let Some(Value::Array(all)) = whole.remove(several) {
            let each = all.iter().flat_map(|of| choices(of, root));
            let each = each.map(|of| if of.contains_key("const") { of } else { merged(whole.clone(), of) });
            // Those may give choices again: what is beside `oneOf` can hold `anyOf`
            return each
                .flat_map(|of| if of.contains_key("const") { vec![of] } else { choices(&of.into(), root) })
                .collect();
        }
    }
    if let Some(Value::Array(types)) = whole.get("type").cloned() {
        return types.into_iter().map(|ty| merged(whole.clone(), Map::from_iter([("type".to_string(), ty)]))).collect();
    }
    vec![whole]
}

/// The schema of one value.
fn only(value: Value) -> Schema {
    match value {
        Value::Null => Map::from_iter([("type".to_string(), json!("null"))]),
        value => Map::from_iter([("const".to_string(), value)]),
    }
}

/// `schema` with what it refers to in it.
fn whole(schema: &Value, root: &Value) -> Schema {
    let Value::Object(schema) = schema else { return Map::new() };
    let mut schema = schema.clone();
    schema.remove("$defs");
    let mut parts = Vec::new();
    if let Some(Value::String(at)) = schema.remove("$ref") {
        parts.extend(at.strip_prefix('#').and_then(|at| root.pointer(at)).cloned());
    }
    if let Some(Value::Array(all)) = schema.remove("allOf") {
        parts.extend(all);
    }
    parts.iter().fold(schema, |schema, part| merged(whole(part, root), schema))
}

/// `a` with what `b` says: the fields of both.
fn merged(mut a: Schema, b: Schema) -> Schema {
    for (key, value) in b {
        let both = match (a.remove(&key), value) {
            (Some(Value::Object(mut a)), Value::Object(b))
                if ["properties", "patternProperties"].contains(&key.as_str()) =>
            {
                a.extend(b);
                Value::Object(a)
            }
            (Some(Value::Array(mut a)), Value::Array(b)) if key == "required" => {
                a.extend(b);
                Value::Array(a)
            }
            (_, value) => value,
        };
        a.insert(key, both);
    }
    a
}

#[cfg(test)]
mod tests {
    use super::*;

    fn method(name: &str, takes: Value, gives: Value) -> Method {
        let summary = "Says something".to_string();
        Method { name: name.into(), summary, changes: false, starts_run: false, takes, gives }
    }

    /// What `is` breaks of `was`, as what a call takes and as what it gives.
    fn lost(was: Value, is: Value) -> [Vec<String>; 2] {
        let of = |takes: &Value, gives: &Value| described(&[method("a", takes.clone(), gives.clone())], &[]);
        let any = json!({});
        [broken(&of(&was, &any), &of(&is, &any)), broken(&of(&any, &was), &of(&any, &is))]
    }

    fn object(properties: Value, required: Value) -> Value {
        json!({ "type": "object", "properties": properties, "required": required })
    }

    #[test]
    fn growing_breaks_nothing() {
        let was = json!({ "$ref": "#/$defs/Edit", "$defs": { "Edit": { "oneOf": [
            object(json!({ "op": { "const": "a" }, "of": { "anyOf": [{ "$ref": "#/$defs/Edit" }, { "type": "null" }] } }),
                json!(["op"])),
            object(json!({ "op": { "const": "b" }, "unit": { "enum": ["uV", "mV"] } }), json!(["op"])),
        ] } } });
        let mut is = was.clone();
        let choices = is["$defs"]["Edit"]["oneOf"].as_array_mut().unwrap();
        choices[0]["properties"]["more"] = json!({ "type": ["integer", "null"] });
        // Each value with its words: the same values
        choices[1]["properties"]["unit"] = json!({ "description": "The unit",
            "oneOf": [{ "const": "mV", "description": "Thousandth" }, { "const": "uV" }, { "const": "V" }] });
        choices.push(object(json!({ "op": { "const": "c" } }), json!(["op"])));
        assert_eq!(lost(was.clone(), is), [Vec::<String>::new(), Vec::new()]);
        assert_eq!(lost(was.clone(), was), [Vec::<String>::new(), Vec::new()]);
    }

    #[test]
    fn what_breaks_a_caller_is_named() {
        let was =
            object(json!({ "doc": { "type": "string" }, "n": { "type": "integer", "maximum": 9 } }), json!(["doc"]));
        let is = object(json!({ "n": { "type": "integer", "maximum": 5 } }), json!(["n"]));
        let [takes, gives] = lost(was.clone(), is);
        assert_eq!(
            takes,
            ["a takes.doc was removed", "a takes.n: `maximum` takes less than it did", "a takes.n must be given now"]
        );
        assert_eq!(gives, ["a gives.doc was removed", "a gives.doc may be missing now"]);

        let mut is = was.clone();
        is["properties"]["doc"] = json!({ "type": ["string", "null"] });
        assert_eq!(lost(was.clone(), is), [vec![], vec!["a gives.doc may be null now".to_string()]]);
        let mut is = was.clone();
        is["properties"]["doc"] = json!({ "type": "integer" });
        assert_eq!(lost(was, is)[0], ["a takes.doc: string was removed"]);
        assert_eq!(lost(json!({ "enum": ["x", "y"] }), json!({ "enum": ["y"] }))[0], ["a takes: \"x\" was removed"]);
    }

    #[test]
    fn a_call_and_a_document_keep_their_names() {
        let kind = |name: &str| DocKind { kind: name.into(), summary: String::new(), edit: json!({}), body: json!({}) };
        let was = described(&[method("a", json!({}), json!({}))], &[kind("session")]);
        let mut starts = method("a", json!({}), json!({}));
        starts.starts_run = true;
        let now = described(&[starts], &[kind("sessions")]);
        let said = ["a: `starts_run` was false and is true", "the document session was removed"];
        assert_eq!(broken(&was, &now), said);
        assert_eq!(broken(&was, &described(&[], &[kind("session")])), ["a was removed"]);
    }

    /// The core's own. Not with the operation of the tests in it.
    #[cfg(not(feature = "test-ops"))]
    #[test]
    fn the_cores_calls_only_grow() {
        use kitchen_client::Runtime as _;
        let folder = crate::tests::Folder::new("api_lock");
        let core = crate::Core::new(&folder.0, Vec::new()).unwrap();
        let file = Path::new(env!("CARGO_MANIFEST_DIR")).join("api.lock.json");
        let (methods, kinds) = core.local().methods(&crate::tests::ana()).unwrap();
        holds(&file, &methods, &kinds);
    }
}
