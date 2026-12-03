//! `dspk serve`'s `pipeline` plugin: a page writes a chain's output here (a page runs no jobs of
//! its own). The page sends the spec it would run on a computer, the new file's path under the
//! data root, and the text of every script node (a page keeps its scripts in the browser's storage,
//! not on the server). The server checks it all, then runs the spec once, under the data root:
//! - the page must be paired with control (running a spec writes a file and may run code);
//! - the read node names one recording under the root (no lists or merges yet);
//! - the output is a new path under the root (never overwritten);
//! - a remap's channel-map file is under the root;
//! - each script is a `.py` or `.rs` file name, written to the page's scratch folder (as Code's
//!   Run does, `ScriptsPlugin`), and the node is pointed at it;
//! - one write node (a branched spec is sent as one call per output).
//!
//! The call answers when the file is written (`{"output": <path under the root>}`); the page shows
//! the job running until then.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use dspk_pipeline::{Input, Node, PipelineSpec};
use dspk_stream::files::DataRoot;
use dspk_stream::{PluginContext, ServerPlugin, StreamError, StreamResult};

/// What a page sends to write one output.
#[derive(serde::Deserialize)]
struct WriteRequest {
    spec: PipelineSpec,
    /// The new file, relative to the data root.
    output: String,
    /// Each script node's text, by the path its node names.
    #[serde(default)]
    scripts: BTreeMap<String, String>,
}

/// The `pipeline` plugin over the server's data root (`None`: the server serves no files).
pub struct PipelinePlugin(pub Option<DataRoot>);

fn server(m: impl Into<String>) -> StreamError {
    StreamError::Server(m.into())
}

impl ServerPlugin for PipelinePlugin {
    fn id(&self) -> &'static str {
        "pipeline"
    }

    fn writes(&self, method: &str, body: &[u8]) -> Option<String> {
        let w: WriteRequest = (method == "write").then(|| serde_json::from_slice(body).ok()).flatten()?;
        let scripts = if w.scripts.is_empty() {
            String::new()
        } else {
            format!(" (ran {})", w.scripts.keys().cloned().collect::<Vec<_>>().join(", "))
        };
        Some(format!("wrote {}{scripts}", w.output))
    }

    fn call(&self, method: &str, body: &[u8], context: &PluginContext) -> StreamResult<Vec<u8>> {
        if method != "write" {
            return Err(server(format!("pipeline: no method {method:?} (write)")));
        }
        if !context.may_write {
            return Err(server("writing an output needs a page paired with control"));
        }
        let Some(root) = &self.0 else {
            return Err(server("this server serves no files (start it with --data)"));
        };
        let request: WriteRequest = serde_json::from_slice(body).map_err(|e| server(format!("pipeline: {e}")))?;
        let output = request.output.clone();
        let spec = checked(request, root, &scratch(&context.peer))?;
        dspk_pipeline::run_with(&spec, root.path(), crate::commands::run::open, |_| true)
            .map_err(|e| server(format!("{output}: {e}")))?;
        serde_json::to_vec(&serde_json::json!({ "output": output })).map_err(|e| server(e.to_string()))
    }
}

/// The page's scratch folder for scripts (one per paired page, as Code's Run uses).
fn scratch(peer: &str) -> PathBuf {
    let peer: String = peer.chars().map(|c| if c.is_ascii_alphanumeric() || c == '-' { c } else { '_' }).collect();
    kitchen_scripts::worker::scratch_root()
        .join("served")
        .join(if peer.is_empty() { "page" } else { &peer })
        .join("pipeline")
}

/// The spec with every path checked and made absolute: the recording and a channel map under the
/// root, the output new under the root, the scripts written to `scratch`.
fn checked(request: WriteRequest, root: &DataRoot, scratch: &Path) -> StreamResult<PipelineSpec> {
    let WriteRequest { mut spec, output, scripts } = request;
    if spec.writes() != 1 {
        return Err(server(format!("one write per call ({} in the spec)", spec.writes())));
    }
    let under = |p: &Path| root.resolve(&p.to_string_lossy());
    for node in spec.nodes.values_mut() {
        match node {
            Node::Read { path, inputs, .. } => match (path.as_mut(), inputs.as_ref()) {
                (Some(p), None) => *p = under(p)?,
                (None, Some(list)) => match list.as_slice() {
                    [Input::Path(p)] => *path = Some(under(p)?),
                    _ => return Err(server("one recording per write (no lists or merges yet)")),
                },
                _ => return Err(server("the read node names no recording")),
            },
            Node::Write { path, .. } => *path = root.resolve_new(&output)?,
            Node::Remap { path: Some(p), .. } => *p = under(p)?,
            Node::Script { path, .. } => {
                let key = path.to_string_lossy().into_owned();
                let text = scripts.get(&key).ok_or_else(|| server(format!("{key}: its text was not sent")))?;
                let name = path
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .filter(|n| n.ends_with(".py") || n.ends_with(".rs"))
                    .ok_or_else(|| server(format!("{key:?}: a .py or .rs file name")))?;
                std::fs::create_dir_all(scratch).map_err(|e| server(format!("{}: {e}", scratch.display())))?;
                let file = scratch.join(&name);
                std::fs::write(&file, text).map_err(|e| server(format!("{}: {e}", file.display())))?;
                *path = file;
            }
            _ => {}
        }
    }
    // Inputs cleared once read's path is set (a spec names one or the other)
    for node in spec.nodes.values_mut() {
        if let Node::Read { path: Some(_), inputs, .. } = node {
            *inputs = None;
        }
    }
    Ok(spec)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request(dir: &Path, script: Option<(&str, &str)>) -> WriteRequest {
        let mut nodes = BTreeMap::new();
        nodes.insert("read".to_string(), serde_json::json!({"op": "read", "path": "rec.bin"}));
        nodes.insert("write".to_string(), serde_json::json!({"op": "write", "path": "ignored.zarr"}));
        let mut edges = vec![serde_json::json!(["read", "write"])];
        if let Some((path, _)) = script {
            nodes.insert("s".to_string(), serde_json::json!({"op": "script", "path": path}));
            edges = vec![serde_json::json!(["read", "s"]), serde_json::json!(["s", "write"])];
        }
        std::fs::write(dir.join("rec.bin"), b"").unwrap();
        let spec = serde_json::json!({"dspk_pipeline": dspk_pipeline::SPEC_VERSION, "nodes": nodes, "edges": edges});
        WriteRequest {
            spec: serde_json::from_value(spec).unwrap(),
            output: "rec.out.zarr".into(),
            scripts: script.map(|(p, t)| [(p.to_string(), t.to_string())].into()).unwrap_or_default(),
        }
    }

    #[test]
    fn a_served_write_is_checked_under_the_data_root_and_gets_its_scripts() {
        let dir = std::env::temp_dir().join(format!("dspk-pipeline-plugin-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let root = DataRoot::new(&dir).unwrap();
        let scratch = dir.join(".scratch");

        let spec = checked(request(&dir, Some(("clip.py", "print(1)"))), &root, &scratch).unwrap();
        let Node::Script { path, .. } = &spec.nodes["s"] else { panic!("script") };
        assert_eq!(std::fs::read_to_string(path).unwrap(), "print(1)");
        let Node::Write { path, .. } = &spec.nodes["write"] else { panic!("write") };
        assert_eq!(path, &root.path().join("rec.out.zarr"));
        let Node::Read { path: Some(path), .. } = &spec.nodes["read"] else { panic!("read") };
        assert_eq!(path, &root.path().join("rec.bin"));

        // A script whose text is missing, one outside a file name, an output that exists, a
        // recording outside the root: refused
        let mut r = request(&dir, Some(("clip.py", "")));
        r.scripts.clear();
        assert!(checked(r, &root, &scratch).is_err());
        assert!(checked(request(&dir, Some(("clip.txt", "x"))), &root, &scratch).is_err());
        std::fs::create_dir(dir.join("rec.out.zarr")).unwrap();
        assert!(checked(request(&dir, None), &root, &scratch).is_err());
        let mut r = request(&dir, None);
        r.output = "new.zarr".into();
        let Some(Node::Read { path, .. }) = r.spec.nodes.get_mut("read") else { panic!("read") };
        *path = Some("../outside.bin".into());
        assert!(checked(r, &root, &scratch).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
