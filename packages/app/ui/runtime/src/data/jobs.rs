//! Long work started from the UI, on its own thread, with progress and cancel ([`JobMessage`],
//! [`Cancel`]): writing a view (its recording through its op chain, dspk-pipeline). Plugins run
//! theirs the same way (electrophysiology: sorting through the separate sorter programs).

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use dspk_pipeline::{OutputFormat, PipelineSpec};

use dspk_session::session::{RecordingRef, ViewDoc};

/// A message from a running job.
#[derive(Debug, Clone)]
pub enum JobMessage {
    /// Progress line for the status bar (and the fraction done when known).
    Progress(String, Option<f32>),
    /// A program's stage `step` of `steps` (from 1) began, with its name (`--progress json`).
    Stage {
        step: usize,
        steps: usize,
        name: String,
    },
    /// A line the program wrote (its log; the job keeps the last ones for Show log).
    Log(String),
    /// Finished: the file written.
    Done(PathBuf),
    Failed(String),
}

/// Cancels a running job.
#[derive(Clone, Default)]
pub struct Cancel {
    flag: Arc<AtomicBool>,
}

impl Cancel {
    pub fn cancel(&self) {
        self.flag.store(true, Ordering::Relaxed);
    }

    pub fn cancelled(&self) -> bool {
        self.flag.load(Ordering::Relaxed)
    }

    /// The flag [`Self::cancel`] sets, for work that checks it itself (neuro-io's writer, a sorter
    /// program's launch).
    pub fn flag(&self) -> Arc<AtomicBool> {
        self.flag.clone()
    }
}

/// The processed recording of `view` written to `output` (Zarr: compressed, parallel; float32).
///
/// A page served by `dspk serve` writes on its server (under its data root, the chain's scripts
/// sent along); a page on its own writes no files yet.
pub fn write_view(view: &ViewDoc, output: PathBuf, send: impl Fn(JobMessage) + Send + Sync + 'static) -> Cancel {
    let spec: PipelineSpec = view.pipeline(output.clone(), OutputFormat::Zarr);
    if crate::platform::remote::served() {
        return crate::platform::remote::write_on_server(spec, output, send);
    }
    if crate::platform::remote::runs_alone() {
        send(JobMessage::Failed("A page on its own writes no files yet: open it from dspk serve".into()));
        return Cancel::default();
    }
    let doing = format!("Writing {}", file_name(&output));
    run_spec(spec, view.recording.clone(), output, doing, "Write failed", send)
}

/// Runs `spec` on its own thread over the part of the recording `rec` names: progress as
/// `<doing> · 40 %`, then [`JobMessage::Done`] with `output`, or `<failed>: <why>`.
fn run_spec(
    spec: PipelineSpec,
    rec: RecordingRef,
    output: PathBuf,
    doing: String,
    failed: &'static str,
    send: impl Fn(JobMessage) + Send + 'static,
) -> Cancel {
    let cancel = Cancel::default();
    let c = cancel.clone();
    std::thread::spawn(move || {
        let base = output.parent().map(Path::to_path_buf).unwrap_or_default();
        let open = |p: &Path, source: Option<&str>| crate::sources::open(p, source);
        let spec = read_range(spec, &rec);
        let result = dspk_pipeline::run_with(&spec, &base, open, |p| {
            let f = p.windows_done as f32 / p.windows.max(1) as f32;
            send(JobMessage::Progress(format!("{doing} · {:.0} %", f * 100.0), Some(f)));
            !c.cancelled()
        });
        send(match result {
            Ok(_) => JobMessage::Done(output),
            Err(e) => JobMessage::Failed(format!("{failed}: {e}")),
        });
    });
    cancel
}

/// The events of `view` (its chain ends with a `crossings` op) written as the Zarr group `output`
/// (inside the recording's `.dspk.zarr`).
pub fn write_events(view: &ViewDoc, output: PathBuf, send: impl Fn(JobMessage) + Send + 'static) -> Cancel {
    let spec: PipelineSpec = view.pipeline(output.clone(), OutputFormat::Events);
    run_spec(spec, view.recording.clone(), output, "Finding events".into(), "Events failed", send)
}

/// `spec` reading only the part of the recording `rec` names (its `start_sec` / `end_sec`, in
/// samples of the recording's rate); unchanged when it names none or the file does not open.
fn read_range(mut spec: PipelineSpec, rec: &RecordingRef) -> PipelineSpec {
    if rec.start_sec.is_none() && rec.end_sec.is_none() {
        return spec;
    }
    let Ok(src) = crate::sources::open(&rec.path, rec.source.as_deref()) else { return spec };
    let (hz, n) = (src.info().sample_rate.rate_hz(), src.info().samples);
    let at = |s: f64| ((s.max(0.0) * hz).round() as u64).min(n);
    for node in spec.nodes.values_mut() {
        if let dspk_pipeline::Node::Read { start, stop, .. } = node {
            *start = rec.start_sec.map(at);
            *stop = rec.end_sec.map(at);
        }
    }
    spec
}

/// Whether `view`'s chain gives events (its last enabled op is `crossings`).
pub fn gives_events(view: &ViewDoc) -> bool {
    view.ops.iter().rev().find(|o| o.enabled).is_some_and(|o| matches!(o.node, dspk_pipeline::Node::Crossings { .. }))
}

/// Whether [`write_branches`] can write `a` and `b` in one read: the same part of the same
/// recording, and no op a branched spec refuses (a resample, a script, events) or that changes
/// what is read (a channel map). A page's server writes one output at a time.
pub fn branches_together(a: &ViewDoc, b: &ViewDoc) -> bool {
    use dspk_pipeline::Node;
    let alone = |v: &ViewDoc| {
        v.ops.iter().filter(|o| o.enabled).any(|o| {
            matches!(o.node, Node::Resample { .. } | Node::Script { .. } | Node::Crossings { .. } | Node::Remap { .. })
        })
    };
    !cfg!(target_family = "wasm") && a.recording == b.recording && !alone(a) && !alone(b)
}

/// Writes several chains of one recording in one read of it (a branched spec: chains that start
/// with the same ops share those nodes in the spec); `outputs[i]` is chain `i`'s file. The chains
/// go together ([`branches_together`]).
pub fn write_branches(
    chains: Vec<ViewDoc>,
    outputs: Vec<PathBuf>,
    send: impl Fn(JobMessage) + Send + 'static,
) -> Cancel {
    let Some(first) = chains.first() else {
        send(JobMessage::Failed("nothing to write".into()));
        return Cancel::default();
    };
    let mut nodes = std::collections::BTreeMap::new();
    let mut edges = Vec::new();
    nodes.insert(
        "read".to_string(),
        dspk_pipeline::Node::Read {
            path: Some(first.recording.path.clone()),
            inputs: None,
            source: first.recording.source.clone(),
            channels: first.recording.channels.clone(),
            start: None,
            stop: None,
        },
    );
    // Shared first ops become shared nodes (keyed by the ops so far)
    let mut ids: std::collections::HashMap<String, String> = std::collections::HashMap::new();
    for (i, (v, out)) in chains.iter().zip(&outputs).enumerate() {
        let (mut last, mut key) = ("read".to_string(), String::new());
        for op in v.ops.iter().filter(|o| o.enabled) {
            key.push_str(&serde_json::to_string(&op.node).unwrap_or_default());
            key.push('|');
            let id = match ids.get(&key) {
                Some(id) => id.clone(),
                None => {
                    let id = format!("n{}", ids.len() + 1);
                    nodes.insert(id.clone(), op.node.clone());
                    edges.push((last.clone(), id.clone()));
                    ids.insert(key.clone(), id.clone());
                    id
                }
            };
            last = id;
        }
        let w = format!("write{}", i + 1);
        nodes.insert(
            w.clone(),
            dspk_pipeline::Node::Write {
                path: out.clone(),
                format: OutputFormat::Zarr,
                compression: None,
                chunk_samples: None,
                parallel: None,
            },
        );
        edges.push((last, w));
    }
    let spec = PipelineSpec {
        dspk_pipeline: dspk_pipeline::SPEC_VERSION,
        name: Some(format!("{} branches", chains.len())),
        nodes,
        edges,
        execution: Default::default(),
    };
    let doing = format!("Writing {} outputs in one read", outputs.len());
    run_spec(spec, first.recording.clone(), outputs[0].clone(), doing, "Write failed", send)
}

/// dspk's project `data` belongs to (kitchen's rule: a result of a result stays in its project).
pub fn project_of(data: &Path) -> kitchen_services::project::ProjectLayout {
    kitchen_services::project::ProjectLayout::of_data(data, "dspk")
}

/// `rec.bin` → `results/rec.<view id>.processed.zarr` in its project: a Write is the user's
/// output (listed in `project.dspk.json`, [`record_result`]), not a cache.
pub fn processed_path(recording: &Path, view: &str) -> PathBuf {
    let stem = recording.file_stem().map_or_else(|| "recording".into(), |n| n.to_string_lossy().into_owned());
    project_of(recording).result(&format!("{stem}.{view}.processed.zarr"))
}

/// `result` (a `kind`: `sorting`, `processed`, `derived`, `recording`), made from `recording`,
/// listed in the project file beside the recording (`project.dspk.json`), so opening the project
/// finds it. A project the app cannot write is only not listed (logged).
#[cfg(not(target_family = "wasm"))]
pub fn record_result(recording: &Path, result: &Path, kind: &str) {
    record_result_in(recording, recording, result, kind);
}

/// [`record_result`] in the project of `project` (a result kept in another folder is listed in
/// that folder's project too, so it opens there with what it came from).
#[cfg(not(target_family = "wasm"))]
pub fn record_result_in(project: &Path, recording: &Path, result: &Path, kind: &str) {
    use kitchen_services::project::{ProjectFile, ResultFile, unix_now};
    let made_by = concat!("dspk ", env!("CARGO_PKG_VERSION"));
    let layout = project_of(project);
    let entry = ResultFile {
        path: result.to_path_buf(),
        kind: kind.to_string(),
        from: vec![recording.to_path_buf()],
        made_by: made_by.to_string(),
        created_unix: unix_now(),
    };
    if let Err(e) = ProjectFile::record_result(&layout, entry, made_by) {
        tracing::warn!("{}: {e}", layout.project_file().display());
    }
}

pub fn file_name(p: &Path) -> String {
    p.file_name().map_or_else(|| p.display().to_string(), |n| n.to_string_lossy().into_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_paths() {
        assert_eq!(processed_path(Path::new("/d/rec.bin"), "v2"), PathBuf::from("/d/results/rec.v2.processed.zarr"));
        // A result of a result stays in the same project (never results/results/)
        assert_eq!(
            processed_path(Path::new("/d/results/rec.v2.processed.zarr"), "v3"),
            PathBuf::from("/d/results/rec.v2.processed.v3.processed.zarr")
        );
        assert_eq!(project_of(Path::new("/d/results/x.zarr")).project_file(), Path::new("/d/project.dspk.json"));
        assert_eq!(project_of(Path::new("/d/rec.bin")).project_file(), Path::new("/d/project.dspk.json"));
    }
}
