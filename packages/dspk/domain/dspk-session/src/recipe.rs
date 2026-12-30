//! Recipes: a chain of ops saved under a name, reused as one node. A recipe is defined once (in
//! the session, `recipes`, and in the library as `<name>.recipe.json`) and used by any number of
//! recipe nodes, which link to the definition: editing the recipe changes every use, while a use
//! may override some of its values (`overrides`: `"<op>.<key>"` → value).
//!
//! Its ports are typed: a recipe takes a signal and gives a signal, events or a sorting; one that
//! gives a sorting (or is labelled `sorter`) is listed by the Sorting workspace. It carries labels
//! (`filter`, `emg`, `sorter`, …), a version bumped by every edit of the definition, and the dspk
//! version that wrote it.

use std::collections::BTreeMap;
use std::path::Path;

use dspk::io::form::{Form, FormError};
use dspk_pipeline::Node;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::session::OpDoc;

/// The form of a recipe's file as this app writes it (`dspk_recipe` field).
pub const RECIPE_VERSION: u32 = 1;
/// The form of a recipe's file: older ones are read by its steps, newer ones refused.
pub const RECIPE_FORM: Form = Form { what: "a recipe", field: "dspk_recipe", version: RECIPE_VERSION, steps: &[] };
/// File name suffix of a recipe in the library.
pub const RECIPE_SUFFIX: &str = ".recipe.json";

/// What flows through a port.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PortKind {
    /// Samples × channels.
    #[default]
    Signal,
    /// Times (and channels) of events: spikes, triggers.
    Events,
    /// Units and their spikes.
    Sorting,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RecipeDoc {
    /// Version of the file format; must equal [`RECIPE_VERSION`].
    pub dspk_recipe: u32,
    /// Unique in a session and in the library.
    pub name: String,
    /// Bumped by every edit of the definition.
    #[serde(default = "one")]
    pub version: u32,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub description: String,
    /// What it is (`filter`, `reference`, `emg`, `sorter`, …): search, grouping, and where it is
    /// offered.
    #[serde(default)]
    pub labels: Vec<String>,
    #[serde(default)]
    pub input: PortKind,
    #[serde(default)]
    pub output: PortKind,
    /// The chain, in order.
    pub ops: Vec<OpDoc>,
    /// Values shown on a use (`"<op>.<key>"`); empty: every value.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub exposed: Vec<String>,
    /// The dspk version that wrote it (provenance).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub dspk: String,
}

fn one() -> u32 {
    1
}

#[derive(Debug, thiserror::Error)]
pub enum RecipeError {
    #[error("recipe {0}: {1}")]
    Parse(String, String),
    /// Made by a newer program, in a form this one does not know.
    #[error("{0}")]
    Newer(FormError),
    #[error("{0}")]
    Io(String),
}

impl RecipeDoc {
    pub fn new(name: impl Into<String>, labels: Vec<String>, ops: Vec<OpDoc>) -> Self {
        Self {
            dspk_recipe: RECIPE_VERSION,
            name: name.into(),
            version: 1,
            description: String::new(),
            labels,
            input: PortKind::Signal,
            output: PortKind::Signal,
            ops,
            exposed: Vec::new(),
            dspk: env!("CARGO_PKG_VERSION").to_string(),
        }
    }

    /// Whether the Sorting workspace lists it.
    pub fn is_sorter(&self) -> bool {
        self.output == PortKind::Sorting || self.labels.iter().any(|l| l == "sorter")
    }

    /// Its ops with a use's `overrides` applied (`"<op>.<key>"` → value); an override that does
    /// not fit its op is left out.
    pub fn ops_with(&self, overrides: &BTreeMap<String, Value>) -> Vec<OpDoc> {
        self.ops.iter().map(|op| op_with(op, overrides).unwrap_or_else(|_| op.clone())).collect()
    }

    /// As [`Self::ops_with`], but an override that does not fit its op is an error.
    pub fn try_ops_with(&self, overrides: &BTreeMap<String, Value>) -> Result<Vec<OpDoc>, String> {
        self.ops.iter().map(|op| op_with(op, overrides)).collect()
    }

    pub fn from_json(text: &str) -> Result<Self, RecipeError> {
        let parse = |why: String| RecipeError::Parse("?".into(), why);
        let mut value: Value = serde_json::from_str(text).map_err(|e| parse(e.to_string()))?;
        RECIPE_FORM.upgrade(&mut value).map_err(|e| match e {
            FormError::Newer { .. } => RecipeError::Newer(e),
            FormError::Invalid(why) => parse(why),
        })?;
        dspk_pipeline::check_pins(&mut value).map_err(parse)?;
        let mut r: Self = serde_json::from_value(value).map_err(|e| parse(e.to_string()))?;
        crate::versions::pin_recipe(&mut r);
        Ok(r)
    }

    pub fn load(path: &Path) -> Result<Self, RecipeError> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| RecipeError::Io(format!("{}: {e}", crate::paths::short_path(&path))))?;
        Self::from_json(&text).map_err(|e| match e {
            RecipeError::Parse(_, m) => RecipeError::Parse(crate::paths::short_path(&path), m),
            other => other,
        })
    }

    /// JSON Schema of a recipe file.
    pub fn json_schema() -> String {
        serde_json::to_string_pretty(&schemars::schema_for!(RecipeDoc)).expect("a schema always serializes")
    }
}

/// `op` with its values in `overrides` applied.
fn op_with(op: &OpDoc, overrides: &BTreeMap<String, Value>) -> Result<OpDoc, String> {
    let prefix = format!("{}.", op.id);
    let mine: Vec<(&str, &Value)> =
        overrides.iter().filter_map(|(k, v)| k.strip_prefix(&prefix).map(|key| (key, v))).collect();
    if mine.is_empty() {
        return Ok(op.clone());
    }
    let mut value = serde_json::to_value(&op.node).unwrap_or(Value::Null);
    for (key, v) in mine {
        value[key] = v.clone();
    }
    let node = serde_json::from_value::<Node>(value).map_err(|e| format!("{}: {e}", op.id))?;
    Ok(OpDoc { node, ..op.clone() })
}

/// `Spike band (CMR)` → `spike-band-cmr`
pub fn file_stem(name: &str) -> String {
    let s: String = name.chars().map(|c| if c.is_alphanumeric() { c.to_ascii_lowercase() } else { '-' }).collect();
    s.split('-').filter(|p| !p.is_empty()).collect::<Vec<_>>().join("-")
}

/// The recipes in `dir` (`*.recipe.json`), by name; unreadable files are reported and left out.
pub fn library(dir: &Path) -> (Vec<RecipeDoc>, Vec<String>) {
    let mut found = Vec::new();
    let mut errors = Vec::new();
    if let Ok(entries) = std::fs::read_dir(dir) {
        for e in entries.flatten() {
            let p = e.path();
            if p.file_name().is_some_and(|n| n.to_string_lossy().ends_with(RECIPE_SUFFIX)) {
                match RecipeDoc::load(&p) {
                    Ok(r) => found.push(r),
                    Err(e) => errors.push(e.to_string()),
                }
            }
        }
    }
    found.sort_by(|a, b| a.name.cmp(&b.name));
    (found, errors)
}

/// Recipes that come with the app.
pub fn builtin() -> Vec<RecipeDoc> {
    let op = |id: &str, node: Value| {
        let mut node: Node = serde_json::from_value(node).expect("built-in recipe ops are valid");
        node.pin_newest();
        OpDoc { id: id.into(), enabled: true, node }
    };
    let mut spike = RecipeDoc::new(
        "Spike band",
        vec!["filter".into(), "reference".into(), "ephys".into()],
        vec![
            op("bandpass", json!({"op": "iir", "band": "bandpass", "cutoff": [300.0, 6000.0]})),
            op("cmr", json!({"op": "cmr"})),
        ],
    );
    spike.description = "Band-pass 300–6000 Hz then common median reference: what sorters expect.".into();
    let mut lfp = RecipeDoc::new(
        "LFP",
        vec!["filter".into(), "ephys".into()],
        vec![
            op("lowpass", json!({"op": "iir", "band": "lowpass", "cutoff": [300.0], "order": 4})),
            op("car", json!({"op": "car"})),
        ],
    );
    lfp.description = "Low-pass 300 Hz then common average reference.".into();
    let mut emg = RecipeDoc::new(
        "EMG envelope",
        vec!["filter".into(), "emg".into()],
        vec![
            op("bandpass", json!({"op": "iir", "band": "bandpass", "cutoff": [20.0, 450.0], "order": 4})),
            op("energy", json!({"op": "teager_kaiser"})),
            op("smooth", json!({"op": "gaussian_smooth", "sigma_samples": 20.0})),
        ],
    );
    emg.description = "Band-pass 20–450 Hz, Teager–Kaiser energy, Gaussian smoothing.".into();
    let mut mains = RecipeDoc::new(
        "Mains removal (60 Hz)",
        vec!["filter".into()],
        vec![
            op("notch60", json!({"op": "notch", "freq": 60.0, "q": 30.0})),
            op("notch120", json!({"op": "notch", "freq": 120.0, "q": 30.0})),
        ],
    );
    mains.description = "Notches at 60 Hz and its first harmonic.".into();
    let mut rectified = RecipeDoc::new(
        "EMG envelope (rectified)",
        vec!["filter".into(), "emg".into()],
        vec![
            op("bandpass", json!({"op": "iir", "band": "bandpass", "cutoff": [20.0, 450.0], "order": 4})),
            op("rectify", json!({"op": "rectify"})),
            op("lowpass", json!({"op": "iir", "band": "lowpass", "cutoff": [6.0], "order": 4})),
        ],
    );
    rectified.description = "Band-pass 20–450 Hz, full-wave rectification, low-pass 6 Hz: the linear envelope.".into();
    let mut rms = RecipeDoc::new(
        "RMS envelope",
        vec!["filter".into(), "emg".into()],
        vec![
            op("square", json!({"op": "square"})),
            op("lowpass", json!({"op": "iir", "band": "lowpass", "cutoff": [10.0], "order": 4})),
            op("sqrt", json!({"op": "sqrt"})),
        ],
    );
    rms.description = "Square, low-pass 10 Hz (a moving mean of the power), square root: the moving RMS.".into();
    let mut onsets = RecipeDoc::new(
        "EMG onsets",
        vec!["events".into(), "emg".into()],
        vec![
            op("bandpass", json!({"op": "iir", "band": "bandpass", "cutoff": [20.0, 450.0], "order": 4})),
            op("rectify", json!({"op": "rectify"})),
            op("lowpass", json!({"op": "iir", "band": "lowpass", "cutoff": [6.0], "order": 4})),
            op(
                "crossings",
                json!({"op": "crossings", "level": 50.0, "release": 25.0, "min_duration_ms": 30.0, "refractory_ms": 80.0}),
            ),
        ],
    );
    onsets.description = "The linear envelope, then its crossings of a level: contractions as events (set the level with the ruler on the traces; a Write saves them).".into();
    let mut all = vec![spike, lfp, emg, rectified, rms, mains, onsets];
    for recipe in &mut all {
        // A new version of one of its operations is a new version of it: a run of it is not reused
        recipe.version += recipe.ops.iter().map(|op| op.node.version() - 1).sum::<u32>();
    }
    all
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_overrides_apply_and_round_trip() {
        let r = builtin().remove(0);
        let mut over = BTreeMap::new();
        over.insert("bandpass.cutoff".to_string(), json!([500.0, 5000.0]));
        let ops = r.ops_with(&over);
        assert_eq!(serde_json::to_value(&ops[0].node).unwrap()["cutoff"], json!([500.0, 5000.0]));
        assert_eq!(RecipeDoc::from_json(&serde_json::to_string(&r).unwrap()).unwrap(), r);
        assert!(!r.is_sorter());
        assert!(RecipeDoc::json_schema().contains("dspk_recipe"));
        assert_eq!(file_stem("Mains removal (60 Hz)"), "mains-removal-60-hz");
    }

    #[test]
    fn test_builtin_ops_are_view_ops() {
        for r in builtin() {
            for op in &r.ops {
                assert!(op.node.stage().is_ok(), "{}: {}", r.name, op.id);
            }
        }
    }
}
