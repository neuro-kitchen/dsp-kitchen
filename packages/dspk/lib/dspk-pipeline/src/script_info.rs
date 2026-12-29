//! What a script says it is, read from its text (no Python, no compiler): the Pipeline's catalog
//! lists the scripts folder with it, Code's "Add to pipeline" and the inspector take its
//! parameters from it. Running it is [`crate::script`]'s (off the browser).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use kitchen_contract::{Language, ParamSpec};
use kitchen_scripts::{Options, Script};
use serde_json::{Value, json};

/// The names a dsp-kitchen script's decorators and headers go by, and its port types.
pub fn options() -> Options {
    Options::new("dspk", &["signal", "events", "table", "sorting"], "signal")
}

/// A script as a pipeline step.
#[derive(Clone, Debug, PartialEq)]
pub struct ScriptInfo {
    /// Its file.
    pub path: PathBuf,
    /// Its language.
    pub language: Language,
    /// `sha256:<hex>` of its content when it was read: an edited script is another op.
    pub hash: String,
    /// Its name for people (the decorator's `name`, else the function's).
    pub title: String,
    /// One line.
    pub summary: String,
    /// Its parameters, with their defaults.
    pub params: Vec<ParamSpec>,
    /// Why it cannot be a pipeline step (empty: it can).
    pub problems: Vec<String>,
}

impl ScriptInfo {
    /// Whether it can be a pipeline step.
    pub fn usable(&self) -> bool {
        self.problems.is_empty()
    }

    /// Every parameter at its default, as the `script` node takes them.
    pub fn defaults(&self) -> BTreeMap<String, Value> {
        self.params.iter().map(|p| (p.name.clone(), p.default.to_json())).collect()
    }

    /// The `script` node (spec JSON) running it with its defaults.
    pub fn node(&self) -> Value {
        json!({"op": "script", "path": self.path, "params": self.defaults()})
    }
}

/// The script `text` at `path` (`.py` or `.rs`), if it declares an operation.
pub fn describe(path: &Path, text: &str) -> Option<ScriptInfo> {
    let script = Script::from_text(path, text, &options());
    let interface = script.interface?;
    let mut problems = script.problems;
    if interface.inputs.len() != 1 {
        problems.push(format!("a pipeline script takes one signal; it takes {}", interface.inputs.len()));
    }
    match interface.outputs.as_slice() {
        [o] if o.ty.0 == "signal" => {}
        [o] => problems.push(format!("it gives a {} (a pipeline script gives the signal)", o.ty.0)),
        all => problems.push(format!("a pipeline script gives one signal; it gives {}", all.len())),
    }
    Some(ScriptInfo {
        path: path.to_path_buf(),
        language: script.language,
        hash: script.hash,
        title: interface.title,
        summary: interface.summary,
        params: interface.params,
        problems,
    })
}

/// The scripts in `dir` (and its folders) that declare an operation, by path.
#[cfg(not(target_family = "wasm"))]
pub fn scan(dir: &Path) -> Vec<ScriptInfo> {
    fn walk(dir: &Path, depth: usize, out: &mut Vec<ScriptInfo>) {
        let Ok(entries) = std::fs::read_dir(dir) else { return };
        for e in entries.flatten() {
            let path = e.path();
            let name = e.file_name().to_string_lossy().into_owned();
            if name.starts_with('.') || name == "target" || name == "__pycache__" {
                continue;
            }
            if path.is_dir() {
                if depth < 4 {
                    walk(&path, depth + 1, out);
                }
            } else if path.extension().is_some_and(|e| e == "py" || e == "rs")
                && let Ok(text) = std::fs::read_to_string(&path)
                && let Some(info) = describe(&path, &text)
            {
                out.push(info);
            }
        }
    }
    let mut out = Vec::new();
    walk(dir, 0, &mut out);
    out.sort_by(|a, b| a.path.cmp(&b.path));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_decorated_function_reads_as_a_step_with_its_defaults() {
        let text = "import dspk\n\n@dspk.op(name=\"Soft clip\")\ndef soft_clip(signal, limit: float = 50.0, sharp: bool = True):\n    return signal\n";
        let info = describe(Path::new("/s/soft_clip.py"), text).expect("an operation");
        assert!(info.usable(), "{:?}", info.problems);
        assert_eq!(info.title, "Soft clip");
        assert_eq!(info.defaults().get("limit"), Some(&json!(50.0)));
        assert_eq!(info.node()["op"], "script");
        // Known by its content, which the node saved does not hold
        assert_eq!((info.language, info.hash.clone()), (Language::Python, kitchen_scripts::hash(text.as_bytes())));
        assert!(info.node().get("hash").is_none());
        let edited = describe(Path::new("/s/soft_clip.py"), &text.replace("50.0", "60.0")).unwrap();
        assert_ne!(edited.hash, info.hash);
        // Events out: listed, with why it is not a step
        let events =
            "import dspk\n\n@dspk.op()\n@dspk.output(\"events\", \"events\")\ndef detect(signal):\n    return {}\n";
        let info = describe(Path::new("/s/detect.py"), events).unwrap();
        assert!(!info.usable());
        assert!(describe(Path::new("/s/plain.py"), "print(1)\n").is_none());
    }
}
