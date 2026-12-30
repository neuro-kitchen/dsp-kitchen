//! What the sorter programs say about themselves (`<program> describe`): the sorters each runs and
//! every parameter with its default, its choices and its help.

use std::path::PathBuf;
use std::process::Command;

use super::programs::locate;

/// The sorters (the programs' subcommands) and their names, in menu order.
pub const SORTERS: [(&str, &str); 5] = [
    ("kilosort4", "Kilosort4"),
    ("emusort", "EMUsort"),
    ("mountainsort5", "MountainSort 5"),
    ("spykingcircus2", "SpyKING CIRCUS 2"),
    ("tridesclous2", "Tridesclous 2"),
];

/// One parameter of a sorter, as its program's `describe` lists it.
#[derive(Debug, Clone, PartialEq)]
pub struct Param {
    pub name: String,
    pub flag: String,
    pub help: String,
    /// The default as text (lists joined by commas); empty when it has none.
    pub default: String,
    pub choices: Vec<String>,
    /// What kind of value it takes (from its default and choices): the control the app shows.
    pub kind: ParamKind,
    /// Its stage, as the program says (`Preprocessing`…); empty: the program does not say.
    pub stage: String,
    /// For a switch, the parameters it turns on (shown under it, folded while it is off).
    pub enables: Vec<String>,
}

/// The kind of a sorter parameter, read from its description.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParamKind {
    /// One of its `choices`: a dropdown.
    Choice,
    /// On or off (a `true` / `false` default): a switch.
    Switch,
    /// A whole number.
    Int,
    /// A number.
    Float,
    /// Several values, comma-separated.
    List,
    /// No default: the sorter decides unless a value is typed.
    Auto,
    /// Any text.
    Text,
}

impl ParamKind {
    /// The kind of parameter `p` of a `describe`.
    pub fn of(p: &serde_json::Value) -> Self {
        use serde_json::Value;
        if p["choices"].as_array().is_some_and(|c| !c.is_empty()) {
            return ParamKind::Choice;
        }
        if p["list"].as_bool() == Some(true) || p["default"].is_array() {
            return ParamKind::List;
        }
        match &p["default"] {
            Value::Bool(_) => ParamKind::Switch,
            Value::Number(n) if n.is_i64() || n.is_u64() => ParamKind::Int,
            Value::Number(_) => ParamKind::Float,
            Value::Null => ParamKind::Auto,
            _ => ParamKind::Text,
        }
    }
}

impl Param {
    /// `value` as the program's flag takes it.
    ///
    /// # Errors
    ///
    /// What the parameter takes, for a value it does not.
    pub fn text_of(&self, value: &serde_json::Value) -> Result<String, String> {
        use serde_json::Value;
        let one = |v: &Value| match v {
            Value::Bool(_) | Value::Number(_) => Some(v.to_string()),
            Value::String(s) => Some(s.trim().to_string()),
            _ => None,
        };
        let text = match value {
            Value::Array(items) => items.iter().map(one).collect::<Option<Vec<_>>>().map(|v| v.join(",")),
            v => one(v),
        };
        let refused = |takes: &str| format!("{} is {takes} (got {value})", self.name);
        let text = text.filter(|t| !t.is_empty()).ok_or_else(|| refused("a value"))?;
        let number = |t: &str| t.parse::<f64>().is_ok_and(f64::is_finite);
        match self.kind {
            ParamKind::Choice if !text.split(',').all(|t| self.choices.iter().any(|c| c == t)) => {
                Err(refused(&format!("one of {}", self.choices.join(", "))))
            }
            ParamKind::Switch if text != "true" && text != "false" => Err(refused("true or false")),
            ParamKind::Int if text.parse::<i64>().is_err() => Err(refused("a whole number")),
            ParamKind::Float if !number(&text) => Err(refused("a number")),
            // An argument of its own, never a flag of the program
            ParamKind::List | ParamKind::Auto | ParamKind::Text
                if text.split(',').any(|t| t.starts_with('-') && !number(t)) =>
            {
                Err(refused("a value that does not begin with a dash"))
            }
            _ => Ok(text),
        }
    }

    /// What it takes, as JSON Schema.
    pub fn schema(&self) -> serde_json::Value {
        use serde_json::json;
        let mut schema = match self.kind {
            ParamKind::Choice => json!({ "enum": self.choices }),
            ParamKind::Switch => json!({ "type": "boolean" }),
            ParamKind::Int => json!({ "type": "integer" }),
            ParamKind::Float => json!({ "type": "number" }),
            ParamKind::List => json!({ "type": "array" }),
            ParamKind::Auto => json!({ "type": ["number", "string"] }),
            ParamKind::Text => json!({ "type": "string" }),
        };
        schema["description"] = self.help.clone().into();
        if !self.default.is_empty() {
            // As its kind writes it: `9`, not `"9"`
            schema["default"] = match self.kind {
                ParamKind::Switch | ParamKind::Int | ParamKind::Float => {
                    serde_json::from_str(&self.default).unwrap_or_else(|_| self.default.clone().into())
                }
                ParamKind::List => self
                    .default
                    .split(',')
                    .map(|v| serde_json::from_str(v).unwrap_or_else(|_| v.into()))
                    .collect::<Vec<serde_json::Value>>()
                    .into(),
                _ => self.default.clone().into(),
            };
        }
        schema
    }
}

/// A sorter and its parameters.
#[derive(Debug, Clone, PartialEq)]
pub struct SorterInfo {
    pub name: String,
    /// Its name as people write it (`Kilosort4`); the name when the program gives none.
    pub title: String,
    pub about: String,
    /// Where to read about it (a link; empty: the program does not say).
    pub citation: String,
    /// Its licence (SPDX).
    pub license: String,
    /// The program that runs it (`dspk-sort-kilosort`).
    pub program: String,
    /// The stages its parameters are grouped in, in order (empty: the program does not say).
    pub stages: Vec<String>,
    /// Reads the raw recording (it filters, re-references and whitens itself); false: the view's
    /// processed recording. Programs older than the `input` field are dspk's sorters: raw.
    pub raw_input: bool,
    pub params: Vec<Param>,
}

/// What the installed programs say about themselves.
#[derive(Debug, Clone, PartialEq)]
pub struct Described {
    pub programs: Vec<PathBuf>,
    pub version: String,
    pub sorters: Vec<SorterInfo>,
}

/// Every installed sorter program's `describe`, their sorters together (blocking: call it off the
/// UI thread).
pub fn describe() -> Result<Described, String> {
    let mut all: Option<Described> = None;
    let mut seen = Vec::new();
    for (sorter, _) in SORTERS {
        let Some(program) = locate(sorter) else { continue };
        if seen.contains(&program) {
            continue;
        }
        seen.push(program.clone());
        let d = describe_one(program)?;
        match &mut all {
            Some(a) => {
                a.programs.extend(d.programs);
                a.sorters.extend(d.sorters);
            }
            None => all = Some(d),
        }
    }
    all.ok_or_else(|| "no sorter program found: Install sorters below (or `dspk sorters install`)".into())
}

/// One program's `describe`.
fn describe_one(program: PathBuf) -> Result<Described, String> {
    let out = Command::new(&program)
        .arg("describe")
        .output()
        .map_err(|e| format!("{}: {e}", dspk_session::paths::short_path(&program)))?;
    if !out.status.success() {
        return Err(format!(
            "{} describe: {}",
            dspk_session::paths::short_path(&program),
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    let v: serde_json::Value = serde_json::from_slice(&out.stdout)
        .map_err(|e| format!("{} describe: {e}", dspk_session::paths::short_path(&program)))?;
    parse_describe(program, &v)
}

/// The sorters of a `describe` document (interface 1).
pub fn parse_describe(program: PathBuf, v: &serde_json::Value) -> Result<Described, String> {
    if v["interface"].as_u64() != Some(1) {
        return Err(format!(
            "{}: describe interface {} (this app reads 1): update the program",
            dspk_session::paths::short_path(&program),
            v["interface"]
        ));
    }
    let text = |x: &serde_json::Value| match x {
        serde_json::Value::Null => String::new(),
        serde_json::Value::String(s) => s.clone(),
        serde_json::Value::Array(a) => {
            a.iter().map(|e| e.as_str().map_or_else(|| e.to_string(), str::to_string)).collect::<Vec<_>>().join(",")
        }
        other => other.to_string(),
    };
    let sorters = v["sorters"]
        .as_array()
        .map(|a| {
            a.iter()
                .map(|s| SorterInfo {
                    name: text(&s["name"]),
                    title: s["title"].as_str().map_or_else(|| text(&s["name"]), str::to_string),
                    about: text(&s["about"]),
                    citation: text(&s["citation"]),
                    license: text(&s["license"]),
                    program: program.file_stem().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(),
                    stages: s["stages"].as_array().map(|c| c.iter().map(text).collect()).unwrap_or_default(),
                    raw_input: s["input"].as_str() != Some("processed"),
                    params: s["parameters"]
                        .as_array()
                        .map(|ps| {
                            ps.iter()
                                .map(|p| Param {
                                    name: text(&p["name"]),
                                    flag: text(&p["flag"]),
                                    help: text(&p["help"]),
                                    default: text(&p["default"]),
                                    choices: p["choices"]
                                        .as_array()
                                        .map(|c| c.iter().map(text).collect())
                                        .unwrap_or_default(),
                                    kind: ParamKind::of(p),
                                    stage: text(&p["stage"]),
                                    enables: p["enables"]
                                        .as_array()
                                        .map(|c| c.iter().map(text).collect())
                                        .unwrap_or_default(),
                                })
                                .collect()
                        })
                        .unwrap_or_default(),
                })
                .collect()
        })
        .unwrap_or_default();
    Ok(Described { programs: vec![program], version: text(&v["version"]), sorters })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_description_is_read() {
        let v = serde_json::json!({"interface": 1, "version": "0.0.5", "sorters": [{"name": "kilosort4", "about": "KS4", "parameters": [
            {"name": "th_universal", "flag": "--th-universal", "help": "h", "default": 9, "choices": [], "list": false},
            {"name": "mode", "flag": "--mode", "help": "", "default": null, "choices": ["a", "b"], "list": false}]}]});
        let d = parse_describe(PathBuf::from("p"), &v).unwrap();
        assert_eq!(d.sorters[0].params[0].default, "9");
        assert_eq!(d.sorters[0].params[1].choices, ["a", "b"]);
        assert_eq!(d.sorters[0].params[0].kind, ParamKind::Int);
        assert_eq!(d.sorters[0].params[1].kind, ParamKind::Choice);
        assert!(d.sorters[0].raw_input, "no input field: a dspk sorter, raw");
        let v = serde_json::json!({"interface": 1, "sorters": [{"name": "x", "input": "processed"}]});
        assert!(!parse_describe(PathBuf::from("p"), &v).unwrap().sorters[0].raw_input);
        assert!(parse_describe(PathBuf::from("p"), &serde_json::json!({"interface": 2})).is_err());
    }

    #[test]
    fn a_value_is_what_its_parameter_takes() {
        use serde_json::json;
        let v = json!({"interface": 1, "sorters": [{"name": "x", "parameters": [
            {"name": "th", "default": 9.0}, {"name": "nt", "default": 61}, {"name": "mode", "choices": ["a", "b"]},
            {"name": "car", "default": true}, {"name": "bands", "default": [1, 2], "list": true},
            {"name": "map", "default": null}]}]});
        let params = parse_describe(PathBuf::from("p"), &v).unwrap().sorters.remove(0).params;
        let read = |i: usize, value: serde_json::Value| params[i].text_of(&value);
        assert_eq!((read(0, json!(8)), read(0, json!("7.5"))), (Ok("8".into()), Ok("7.5".into())));
        assert_eq!(read(1, json!(8.5)).unwrap_err(), "nt is a whole number (got 8.5)");
        assert_eq!(read(2, json!("c")).unwrap_err(), "mode is one of a, b (got \"c\")");
        assert_eq!((read(3, json!(false)), read(4, json!([3, 4]))), (Ok("false".into()), Ok("3,4".into())));
        assert_eq!(read(5, json!(-3)), Ok("-3".into()));
        assert!(read(5, json!("--output")).is_err(), "never a flag");
        let schema: Vec<_> = params.iter().map(super::Param::schema).collect();
        assert_eq!((&schema[1]["type"], &schema[1]["default"]), (&json!("integer"), &json!(61)));
        assert_eq!((&schema[2]["enum"], &schema[4]["default"]), (&json!(["a", "b"]), &json!([1, 2])));
    }
}
