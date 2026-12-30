//! What working on a recording leaves on disk: where processed files go, how a view or several are
//! written ([`run_part`], [`branched`]), and the project file that lists what was made
//! (`project.dspk.json`). The app's jobs, the core's runs and an agent write the same files.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

use dspk_ops::base::{DspResult, RecordingInfo, RecordingSource};
use dspk_pipeline::{Node, OutputFormat, PipelineError, PipelineSpec, Progress, RunReport, SPEC_VERSION};
use kitchen_services::project::ProjectLayout;

use crate::session::{RecordingRef, ViewDoc};

/// What wrote a file, as the project says it (`dspk 0.0.18`).
pub const MADE_BY: &str = concat!("dspk ", env!("CARGO_PKG_VERSION"));

type Opened = DspResult<Box<dyn RecordingSource>>;

/// Runs `spec`, a view's ([`ViewDoc::pipeline`]) or [`branched`], over the part of the recording
/// `rec` names. `open` and `observe` as [`dspk_pipeline::run_with`] takes them.
///
/// # Errors
///
/// Those of [`dspk_pipeline::run_with`]; the unfinished output is removed.
pub fn run_part(
    spec: PipelineSpec,
    rec: &RecordingRef,
    base: &Path,
    open: impl Fn(&Path, Option<&str>) -> Opened,
    observe: impl FnMut(&Progress) -> bool,
) -> Result<Vec<RunReport>, PipelineError> {
    let spec = read_range(spec, rec, &open);
    dspk_pipeline::run_with(&spec, base, open, observe)
}

/// `spec` reading only the part of the recording `rec` names (its `start_sec` / `end_sec`, in
/// samples of the recording's rate); unchanged when it names none or the file does not open.
fn read_range(
    mut spec: PipelineSpec,
    rec: &RecordingRef,
    open: &impl Fn(&Path, Option<&str>) -> Opened,
) -> PipelineSpec {
    if rec.start_sec.is_none() && rec.end_sec.is_none() {
        return spec;
    }
    let Ok(src) = open(&rec.path, rec.source.as_deref()) else { return spec };
    let part = part_of(rec, src.info());
    for node in spec.nodes.values_mut() {
        if let Node::Read { start, stop, .. } = node {
            (*start, *stop) = part;
        }
    }
    spec
}

/// The part of the recording `rec` names, from its first sample to the one after its last.
fn part_of(rec: &RecordingRef, info: &RecordingInfo) -> (Option<u64>, Option<u64>) {
    let at = |s: f64| ((s.max(0.0) * info.sample_rate.rate_hz()).round() as u64).min(info.samples);
    (rec.start_sec.map(at), rec.end_sec.map(at))
}

/// Whether `view`'s chain gives events (its last enabled op is `crossings`).
pub fn gives_events(view: &ViewDoc) -> bool {
    view.ops.iter().rev().find(|o| o.enabled).is_some_and(|o| matches!(o.node, Node::Crossings { .. }))
}

/// Whether one run can write `a` and `b` in one read: the same part of the same
/// recording, and no op a branched spec refuses (a resample, a script, events) or that changes
/// what is read (a channel map). A page's server writes one output at a time.
pub fn branches_together(a: &ViewDoc, b: &ViewDoc) -> bool {
    let alone = |v: &ViewDoc| {
        v.ops.iter().filter(|o| o.enabled).any(|o| {
            matches!(o.node, Node::Resample { .. } | Node::Script { .. } | Node::Crossings { .. } | Node::Remap { .. })
        })
    };
    !cfg!(target_family = "wasm") && a.recording == b.recording && !alone(a) && !alone(b)
}

/// The spec that writes several chains of one recording in one read of it: chains that start with
/// the same ops share those nodes; `outputs[i]` is chain `i`'s file. The chains go together
/// ([`branches_together`]).
pub fn branched(chains: &[ViewDoc], outputs: &[PathBuf]) -> PipelineSpec {
    let recording = chains.first().map(|v| v.recording.clone()).unwrap_or_default();
    let mut nodes = BTreeMap::new();
    let mut edges = Vec::new();
    nodes.insert(
        "read".to_string(),
        Node::Read {
            path: Some(recording.path),
            inputs: None,
            source: recording.source,
            channels: recording.channels,
            start: None,
            stop: None,
        },
    );
    // Shared first ops become shared nodes (keyed by the ops so far)
    let mut ids: HashMap<String, String> = HashMap::new();
    for (i, (v, out)) in chains.iter().zip(outputs).enumerate() {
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
            Node::Write {
                path: out.clone(),
                format: OutputFormat::Zarr,
                compression: None,
                chunk_samples: None,
                parallel: None,
            },
        );
        edges.push((last, w));
    }
    PipelineSpec {
        dspk_pipeline: SPEC_VERSION,
        name: Some(format!("{} branches", chains.len())),
        nodes,
        edges,
        execution: Default::default(),
    }
}

/// dspk's project `data` belongs to (kitchen's rule: a result of a result stays in its project).
pub fn project_of(data: &Path) -> ProjectLayout {
    ProjectLayout::of_data(data, "dspk")
}

/// `rec.bin` → `results/rec.<view id>.processed.zarr` in its project: a Write is the user's
/// output (listed in `project.dspk.json`, [`record_result`]), not a cache.
pub fn processed_path(recording: &Path, view: &str) -> PathBuf {
    let stem = recording.file_stem().map_or_else(|| "recording".into(), |n| n.to_string_lossy().into_owned());
    project_of(recording).result(&format!("{stem}.{view}.processed.zarr"))
}

/// The spec kept beside `written`, what a pipeline wrote; `None` when there is none.
#[cfg(not(target_family = "wasm"))]
fn spec_of(written: &Path) -> Option<PipelineSpec> {
    let mut name = written.file_name()?.to_os_string();
    name.push(dspk_pipeline::PROVENANCE_SUFFIX);
    PipelineSpec::load(&written.with_file_name(name)).ok()
}

/// The steps `written` was made with, in order, for the record of what is made from it: each its
/// `node` and the `version` it was computed with. Empty when nothing beside the file says.
#[cfg(not(target_family = "wasm"))]
pub fn steps_of(written: &Path) -> Vec<serde_json::Value> {
    let Some(spec) = spec_of(written) else { return Vec::new() };
    let Ok(chain) = spec.chain() else { return Vec::new() };
    let step = |(_, node): &(_, &Node)| serde_json::json!({ "node": node.unpinned(), "version": node.version() });
    chain.stages.iter().map(step).collect()
}

/// Whether the file at `written` was made from the same part of `view`'s recording (`info`: what that
/// is) with the steps `view` has now, as the spec kept beside it says; false when there is none.
#[cfg(not(target_family = "wasm"))]
pub fn written_as(written: &Path, view: &ViewDoc, info: &RecordingInfo) -> bool {
    let Some(spec) = spec_of(written) else { return false };
    let Ok(chain) = spec.chain() else { return false };
    let (Node::Read { path, source, channels, start, stop, .. }, rec) = (chain.read.1, &view.recording) else {
        return false;
    };
    let same_recording = path.as_deref() == Some(&*rec.path)
        && *source == rec.source
        && *channels == rec.channels
        && (*start, *stop) == part_of(rec, info);
    // A step that says no version is one of version 1
    let step = |node: &Node| (node.version(), node.unpinned());
    same_recording
        && chain.stages.iter().map(|(_, node)| step(node)).eq(view
            .ops
            .iter()
            .filter(|o| o.enabled)
            .map(|o| step(&o.node)))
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
    let layout = project_of(project);
    let entry = ResultFile {
        path: result.to_path_buf(),
        kind: kind.to_string(),
        from: vec![recording.to_path_buf()],
        made_by: MADE_BY.to_string(),
        created_unix: unix_now(),
    };
    if let Err(e) = ProjectFile::record_result(&layout, entry, MADE_BY) {
        tracing::warn!("{}: {e}", layout.project_file().display());
    }
}

/// Whether `recording` is an NWB Zarr dspk made (listed in its project as a `recording` made by
/// dspk): dspk writes its epochs into it. Never one the user brought.
#[cfg(not(target_family = "wasm"))]
pub fn made_by_dspk(recording: &Path) -> bool {
    use kitchen_services::project::ProjectFile;
    let layout = project_of(recording);
    let Some(project) = ProjectFile::read(&layout) else { return false };
    let rec = ProjectFile::relative(&layout, recording);
    project.results.iter().any(|r| r.kind == "recording" && r.path == rec && r.made_by.starts_with("dspk"))
}

/// The NWB Zarr copy the project lists as made from `recording`, when it is still there.
#[cfg(not(target_family = "wasm"))]
pub fn converted_of(recording: &Path) -> Option<PathBuf> {
    use kitchen_services::project::ProjectFile;
    let layout = project_of(recording);
    let project = ProjectFile::read(&layout)?;
    let rec = ProjectFile::relative(&layout, recording);
    project
        .results
        .iter()
        .filter(|r| r.kind == "recording" && r.from.contains(&rec))
        .map(|r| ProjectFile::resolve(&layout, &r.path))
        .rfind(|p| p.exists())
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

    #[test]
    fn a_file_is_known_by_the_steps_it_was_written_with() {
        let dir = std::env::temp_dir().join(format!("dspk_written_as_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let op = |json: &str| crate::session::OpDoc {
            id: "op".into(),
            enabled: true,
            node: serde_json::from_str(json).unwrap(),
        };
        let mut view = ViewDoc {
            id: "v1".into(),
            drv_id: None,
            name: "v1".into(),
            recording: RecordingRef { path: "/d/rec.bin".into(), ..Default::default() },
            ops: vec![op(r#"{"op":"car"}"#)],
            display: Default::default(),
            plugins: Default::default(),
        };
        let out = dir.join("rec.v1.processed.zarr");
        let read = dspk_ops::base::MemoryRecording::new("rec", vec![0.0; 100], 1, 10.0).unwrap();
        let info = read.info();
        assert!(!written_as(&out, &view, info));
        let spec = view.pipeline(out.clone(), OutputFormat::Zarr).to_json();
        std::fs::write(dir.join("rec.v1.processed.zarr.pipeline.json"), spec).unwrap();
        assert!(written_as(&out, &view, info));
        view.ops.push(op(r#"{"op":"square"}"#));
        assert!(!written_as(&out, &view, info));
        view.ops[1].enabled = false;
        assert!(written_as(&out, &view, info), "a step that is off changes nothing");
        view.recording.end_sec = Some(5.0);
        assert!(!written_as(&out, &view, info), "another part");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn chains_that_begin_alike_share_their_first_ops() {
        let op = |id: &str, json: &str| crate::session::OpDoc {
            id: id.into(),
            enabled: true,
            node: serde_json::from_str(json).unwrap(),
        };
        let recording = RecordingRef { path: "/d/rec.bin".into(), ..Default::default() };
        let view = |id: &str, last: &str| ViewDoc {
            id: id.into(),
            drv_id: None,
            name: id.into(),
            recording: recording.clone(),
            ops: vec![op("car", r#"{"op":"car"}"#), op("last", last)],
            display: Default::default(),
            plugins: Default::default(),
        };
        let (a, b) = (view("a", r#"{"op":"rectify"}"#), view("b", r#"{"op":"square"}"#));
        assert!(branches_together(&a, &b) && !gives_events(&a));
        let spec = branched(&[a.clone(), b], &["/d/a.zarr".into(), "/d/b.zarr".into()]);
        // read, car once, rectify, square, two writes
        assert_eq!((spec.nodes.len(), spec.edges.len(), spec.writes()), (6, 5, 2));
        let events = view("c", r#"{"op":"crossings","level":5.0}"#);
        assert!(gives_events(&events) && !branches_together(&a, &events));
    }
}
