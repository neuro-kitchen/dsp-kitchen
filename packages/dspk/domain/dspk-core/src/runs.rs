//! The work a core does in the background, one job after the other: an operation or a pipeline on
//! recordings ([`run`], kitchen's `run`), the views of a session written (`session.write`), a
//! recording converted (`recording.convert`). They write the files the app and `dspk run` write,
//! with the same functions ([`dspk_session::results`]); a recording is only read.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::time::Duration;

use dspk_ops::base::lease::{self, Lease};
use dspk_pipeline::OutputFormat;
use dspk_session::epoch::EventSetDoc;
use dspk_session::graph::{GraphDoc, GraphNode, NodeKind, Recipes};
use dspk_session::kitchen::{RECIPE_PREFIX, override_key, to_graph, with_params};
use dspk_session::results::{branched, branches_together, gives_events, processed_path, record_result, run_part};
use dspk_session::session::{OpDoc, RecordingRef, SessionDoc, ViewDoc};
use dspk_session::{convert, derived};
use kitchen_client::{AppRun, Cancel, Documents, Job, Made, Method, Produced, Reach, Reply, RuntimeError, Target};
use kitchen_contract::{Format, ParamValue, Type};
use schemars::JsonSchema;
use serde::Deserialize;
use serde::de::DeserializeOwned;
use serde_json::{Value, json};

use crate::offers::Offers;
use crate::plug::{Asked, shown};
use crate::recordings::Recordings;
use crate::{schema_of, sources};

/// The core's own calls: each starts a run.
const WRITE: &str = "session.write";
const CONVERT: &str = "recording.convert";

/// How often a conversion looks whether it was cancelled.
const LOOK: Duration = Duration::from_millis(200);

/// The body of `session.write`.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct WriteBody {
    /// The session's document id.
    doc: String,
    /// The views (or write nodes) to write; left out: the view shown.
    #[serde(default)]
    outputs: Vec<String>,
    /// Where to write, for one view of a signal: a new `.zarr`. Left out:
    /// `results/<recording>.<view>.processed.zarr`. Events go in the recording's own store.
    #[serde(default)]
    to: Option<PathBuf>,
    /// Writes a view again in place of what it wrote before.
    #[serde(default)]
    replace: bool,
    /// What computes: `cpu`, `wgpu`, `cuda`, `hip`; left out: the one in use here.
    #[serde(default)]
    device: Option<String>,
}

/// The body of `recording.convert`.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct ConvertBody {
    /// The recording, as `sources` names it.
    recording: PathBuf,
    /// The new `.nwb.zarr`; left out: beside the recording, with its name.
    #[serde(default)]
    to: Option<PathBuf>,
}

/// What the record of `session.write` says.
#[derive(JsonSchema)]
#[allow(dead_code)]
struct Written {
    /// Per view: its id, the file it is in, `processed` or `events`.
    written: Vec<WrittenFile>,
    /// The device's runtime that computed it.
    computed_on: String,
}

#[derive(JsonSchema)]
#[allow(dead_code)]
struct WrittenFile {
    output: String,
    path: String,
    kind: String,
}

/// What the record of `recording.convert` says.
#[derive(JsonSchema)]
#[allow(dead_code)]
struct Converted {
    /// The new recording.
    path: String,
}

pub(crate) fn methods() -> Vec<Method> {
    let method = |name: &str, summary: &str, takes, gives| Method {
        name: name.into(),
        summary: summary.into(),
        changes: true,
        starts_run: true,
        takes,
        gives,
    };
    vec![
        method(
            WRITE,
            "Writes the views of a session: each recording through the steps of its view, to a new recording in \
             results/ that can be opened and sorted; a view that ends in `crossings` gives its events, added to the \
             session as an event set.",
            schema_of::<WriteBody>(),
            schema_of::<Written>(),
        ),
        method(
            CONVERT,
            "Copies a recording (SpikeGLX, raw binary) to NWB Zarr, which reads fast; the original stays as it is.",
            schema_of::<ConvertBody>(),
            schema_of::<Converted>(),
        ),
    ]
}

pub(crate) fn start(asked: &Asked, method: &str, body: Value) -> Reply<AppRun> {
    match method {
        WRITE => start_write(asked, body_of(method, body)?),
        CONVERT => start_convert(asked, body_of(method, body)?),
        _ => Err(RuntimeError::NotFound(format!("no call {method} (see `methods`)"))),
    }
}

fn body_of<T: DeserializeOwned>(method: &str, body: Value) -> Reply<T> {
    serde_json::from_value(body).map_err(|e| RuntimeError::Invalid(format!("{method}: {e}")))
}

/// What a run computes on.
#[derive(Debug, Clone, Default)]
pub struct RunOn {
    /// The runtime (`cpu`, `wgpu`, `cuda`, `hip`); `None`: the one in use here.
    pub device: Option<String>,
}

impl RunOn {
    /// The one named `device`.
    ///
    /// # Errors
    ///
    /// `invalid` for a name that is none.
    pub fn named(device: Option<String>) -> Reply<Self> {
        const DEVICES: [&str; 4] = ["cpu", "wgpu", "cuda", "hip"];
        match &device {
            Some(name) if !DEVICES.contains(&name.as_str()) => {
                Err(RuntimeError::Invalid(format!("no device {name:?}: one of {}", DEVICES.join(", "))))
            }
            _ => Ok(Self { device }),
        }
    }

    /// The GPU for this job alone, until what is given is dropped; nothing for one on the CPU.
    ///
    /// # Errors
    ///
    /// Who has it.
    pub fn take(&self) -> Result<Option<Lease>, String> {
        (self.device.as_deref() != Some("cpu")).then(lease::batch).transpose()
    }
}

/// The recording and steps of the node `id` of `doc`, a view or a write, as a view.
fn chain(doc: &SessionDoc, id: &str) -> Reply<ViewDoc> {
    if let Some(view) = doc.view(id) {
        return Ok(view.clone());
    }
    if !doc.graph.node(id).is_some_and(|n| matches!(n.kind, NodeKind::View { .. } | NodeKind::Write {})) {
        let there: Vec<&str> = doc.views.iter().map(|v| v.id.as_str()).collect();
        return Err(RuntimeError::NotFound(format!("no view {id:?}: there are {}", there.join(", "))));
    }
    view_of(&doc.graph, &doc.recipes, id).map_err(RuntimeError::Invalid)
}

fn view_of(graph: &GraphDoc, recipes: &Recipes, id: &str) -> Result<ViewDoc, String> {
    let (recording, ops) = graph.chain(id, recipes).ok_or_else(|| format!("{id} is not connected to a recording"))?;
    Ok(ViewDoc {
        id: id.into(),
        drv_id: None,
        name: id.into(),
        recording,
        ops,
        display: Default::default(),
        plugins: Default::default(),
    })
}

/// Writes each chain to its file: a signal as Zarr, events (a chain that ends in `crossings`) as a
/// table's group. Chains of one recording go in one read of it when they can. The runtime that
/// computed them.
///
/// # Errors
///
/// Why one was not written; those before it are.
pub fn write_chains(
    recordings: &Recordings,
    chains: &[(ViewDoc, PathBuf)],
    on: &RunOn,
    cancel: &Cancel,
    progress: &mut dyn FnMut(usize, usize),
) -> Result<String, String> {
    if let Some((view, _)) = chains.iter().find(|(view, _)| !view.ops.iter().any(|op| op.enabled)) {
        return Err(format!("{}: it has no enabled steps to write", view.id));
    }
    let mut together: Vec<Vec<&(ViewDoc, PathBuf)>> = Vec::new();
    for chain in chains {
        match together.iter_mut().find(|group| group.iter().all(|c| branches_together(&c.0, &chain.0))) {
            Some(group) => group.push(chain),
            None => together.push(vec![chain]),
        }
    }
    let _gpu = on.take()?;
    let mut computed_on = String::new();
    let groups = together.len();
    for (i, group) in together.into_iter().enumerate() {
        let (first, out) = group[0];
        for (_, out) in &group {
            if let Some(dir) = out.parent() {
                std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
            }
        }
        let mut spec = if group.len() == 1 {
            let format = if gives_events(first) { OutputFormat::Events } else { OutputFormat::Zarr };
            first.pipeline(out.clone(), format)
        } else {
            let (views, outs): (Vec<ViewDoc>, Vec<PathBuf>) = group.iter().map(|chain| (*chain).clone()).unzip();
            branched(&views, &outs)
        };
        if on.device.is_some() {
            spec.execution.runtime = on.device.clone();
        }
        let base = out.parent().unwrap_or(Path::new(""));
        let open = |path: &Path, source: Option<&str>| recordings.opened(path, source);
        let reports = run_part(spec, &first.recording, base, open, |p| {
            // Each group counts the same: windows of one recording say nothing of another's
            let done = if groups == 1 { p.windows_done } else { i * 1000 + 1000 * p.windows_done / p.windows.max(1) };
            progress(done, if groups == 1 { p.windows } else { groups * 1000 });
            !cancel.is_cancelled()
        })
        .map_err(|e| e.to_string())?;
        computed_on = reports.last().map(|r| r.runtime.to_string()).unwrap_or(computed_on);
    }
    Ok(computed_on)
}

/// Runs an operation, or a pipeline over its sources; its outputs are the runtime's to keep. The
/// options are `source` (which signal of a recording) and `device`.
pub(crate) fn run(
    job: &Job,
    recordings: &Recordings,
    offers: &Offers,
    cancel: &Cancel,
    progress: &mut dyn FnMut(usize, usize),
) -> Result<Vec<Produced>, String> {
    let option = |name: &str| job.options.get(name).and_then(Value::as_str).map(str::to_string);
    let on = RunOn::named(option("device")).map_err(|e| e.to_string())?;
    let recording = |path: &Path| RecordingRef {
        path: path.to_path_buf(),
        source: option("source").filter(|s| !s.is_empty()),
        ..Default::default()
    };
    let chains: Vec<(String, ViewDoc)> = match &job.target {
        Target::Op { op, .. } => {
            let mut inputs = job.inputs.values();
            let (Some(path), None) = (inputs.next(), inputs.next()) else {
                return Err(format!("{op} takes one recording"));
            };
            let view = ViewDoc {
                id: "signal".into(),
                drv_id: None,
                name: op.clone(),
                recording: recording(path),
                ops: steps(op, &job.params, offers)?,
                display: Default::default(),
                plugins: Default::default(),
            };
            vec![("signal".into(), view)]
        }
        Target::Pipeline { pipeline } => {
            let mut sources = GraphDoc::default();
            for name in pipeline.sources.keys() {
                let path = job.inputs.get(name).ok_or_else(|| format!("no recording for the source {name}"))?;
                let kind = NodeKind::Source { recording: recording(path) };
                sources.nodes.push(GraphNode { id: name.clone(), x: 0.0, y: 0.0, kind });
            }
            // A node that says no version is one of version 1, as the run's key has it
            let template = |op: &str| {
                let mut node = offers.template(op)?;
                node.pin(1);
                Some(node)
            };
            let (graph, problems) = to_graph(pipeline, &sources, &template);
            if !problems.is_empty() {
                return Err(problems.iter().map(ToString::to_string).collect::<Vec<_>>().join("; "));
            }
            let recipes: Recipes = offers.recipes().into_iter().map(|r| (r.name.clone(), r)).collect();
            // `to_graph` makes one node an output, in the outputs' order
            let ends = graph.nodes.iter().filter(|n| matches!(n.kind, NodeKind::View { .. } | NodeKind::Write {}));
            let named = pipeline.outputs.keys().zip(ends);
            named
                .map(|(name, node)| view_of(&graph, &recipes, &node.id).map(|view| (name.clone(), view)))
                .collect::<Result<_, String>>()?
        }
    };
    let mut files = Vec::new();
    let mut made = Vec::new();
    for (i, (name, view)) in chains.into_iter().enumerate() {
        let path = job.out_dir.join(format!("output{}.zarr", i + 1));
        let ty = Type::new(if gives_events(&view) { "events" } else { sources::RECORDING });
        made.push(Produced { name, path: path.clone(), ty, format: Format("zarr".into()) });
        files.push((view, path));
    }
    write_chains(recordings, &files, &on, cancel, progress)?;
    Ok(made)
}

/// The steps the operation `op` is with `params`: one, or a recipe's.
fn steps(op: &str, params: &BTreeMap<String, ParamValue>, offers: &Offers) -> Result<Vec<OpDoc>, String> {
    if let Some(name) = op.strip_prefix(RECIPE_PREFIX) {
        let recipe = offers.recipe(name).ok_or_else(|| format!("no recipe {name:?}"))?;
        let own = params.iter().map(|(name, value)| (override_key(name), value.to_json())).collect();
        return recipe.try_ops_with(&own);
    }
    let start = offers.template(op).ok_or_else(|| format!("no operation {op:?}"))?;
    Ok(vec![OpDoc { id: "op".into(), enabled: true, node: with_params(&start, params)? }])
}

/// One view to write, and where.
struct Writing {
    view: ViewDoc,
    out: PathBuf,
    events: bool,
}

fn start_write(asked: &Asked, body: WriteBody) -> Reply<AppRun> {
    let doc = asked.session(&body.doc)?;
    let mut ids = body.outputs;
    if ids.is_empty() {
        let active = doc.active_view.clone();
        ids.push(active.ok_or_else(|| RuntimeError::Invalid("the session has no view yet (open_view)".into()))?);
    }
    if body.to.is_some() && ids.len() != 1 {
        return Err(RuntimeError::Invalid("`to` is the file of one view: leave it out to write several".into()));
    }
    let on = RunOn::named(body.device)?;
    let mut writing: Vec<Writing> = Vec::new();
    for id in &ids {
        let view = chain(&doc, id)?;
        if !view.ops.iter().any(|op| op.enabled) {
            return Err(RuntimeError::Invalid(format!("{id}: it has no enabled steps to write")));
        }
        let recording = asked.path(&view.recording.path)?;
        asked.recordings.format(&recording)?;
        let events = gives_events(&view);
        let out = match &body.to {
            Some(_) if events => {
                return Err(RuntimeError::Invalid(format!("{id} gives events: they go in the recording's own store")));
            }
            Some(to) if to.extension().is_none_or(|e| e != "zarr") => {
                return Err(RuntimeError::Invalid(format!("{}: a view is written to a .zarr", to.display())));
            }
            Some(to) => asked.new_path(to)?,
            None if events => asked.path(&derived::events_group(&recording, id))?,
            None => asked.path(&processed_path(&recording, id))?,
        };
        if out == recording {
            return Err(RuntimeError::Forbidden(format!("{} is the recording itself", out.display())));
        }
        if out.exists() && !body.replace {
            return Err(RuntimeError::Invalid(format!(
                "{} is there: open it, or write it again in its place with `replace`",
                asked.shown(&out)
            )));
        }
        if body.to.is_some() && out.exists() && !written_by_dspk(&out) {
            return Err(RuntimeError::Forbidden(format!(
                "{} was not written by dspk: only what it wrote is written again",
                asked.shown(&out)
            )));
        }
        writing.push(Writing { view, out, events });
    }

    let (documents, recordings) = (asked.documents.clone(), asked.recordings.clone());
    let (caller, folder, id) = (asked.caller.clone(), asked.folder.to_path_buf(), body.doc);
    let asked_for = ParamValue::Text(ids.join(", "));
    let run = AppRun::new(move |cancel, progress| {
        for one in writing.iter().filter(|one| one.events) {
            derived::ensure(&one.view.recording.path, &["/events"]).map_err(|e| e.to_string())?;
        }
        let chains: Vec<(ViewDoc, PathBuf)> = writing.iter().map(|one| (one.view.clone(), one.out.clone())).collect();
        let computed_on = write_chains(&recordings, &chains, &on, cancel, progress)?;
        let mut files = Vec::new();
        for one in &writing {
            let (kind, recording) = (if one.events { "events" } else { "processed" }, &one.view.recording.path);
            if one.events {
                let kept = doc.event_sets.iter().find(|set| set.table == one.out).cloned();
                // The set keeps its look when it is found again
                let set =
                    kept.unwrap_or_else(|| EventSetDoc::new(recording.clone(), one.view.name.clone(), one.out.clone()));
                add_to_session(&documents, &caller, &id, json!({ "command": "set_event_set", "set": set }));
            } else {
                record_result(recording, &one.out, kind);
            }
            files.push(json!({ "output": one.view.id, "path": shown(&folder, &one.out), "kind": kind }));
        }
        Ok(Made::nothing().with("written", files).with("computed_on", computed_on))
    });
    Ok(run.with("outputs", asked_for))
}

/// Whether a pipeline wrote `file`: its steps are kept beside it. A recording somebody brought has none.
fn written_by_dspk(file: &Path) -> bool {
    dspk::io::written::provenance_path(file).is_file()
}

/// Applies `edit`, what a run found, to the session `doc`. Closed meanwhile, it finds the file the
/// next time it opens the recording.
fn add_to_session(documents: &Documents, caller: &kitchen_client::Caller, doc: &str, edit: Value) {
    if let Err(e) = documents.apply_by(caller, Reach::Everything, doc, vec![edit], None) {
        tracing::warn!("a run's result was not added to its session: {e}");
    }
}

fn start_convert(asked: &Asked, body: ConvertBody) -> Reply<AppRun> {
    let recording = asked.path(&body.recording)?;
    asked.recordings.format(&recording)?;
    if !convert::convertible(&recording) {
        return Err(RuntimeError::Invalid(format!(
            "{} is Zarr already, or of a format that is not converted (SpikeGLX and raw binary are)",
            body.recording.display()
        )));
    }
    let out = match &body.to {
        Some(to) if !to.to_string_lossy().ends_with(".nwb.zarr") => {
            return Err(RuntimeError::Invalid(format!("{}: a recording is converted to a .nwb.zarr", to.display())));
        }
        Some(to) => asked.new_path(to)?,
        None => convert::nwb_path(&recording),
    };
    if out.exists() {
        return Err(RuntimeError::Invalid(format!("{} is there: open it", asked.shown(&out))));
    }
    let said = ParamValue::Text(asked.shown(&recording));
    let path = asked.shown(&out);
    let run = AppRun::new(move |cancel, progress| {
        converted(&recording, &out, cancel, progress)?;
        record_result(&recording, &out, "recording");
        Ok(Made::nothing().with("path", path))
    });
    Ok(run.with("recording", said))
}

/// Converts on a thread of its own, so that this one hears of a cancel while a piece is written.
fn converted(
    recording: &Path,
    out: &Path,
    cancel: &Cancel,
    progress: &mut dyn FnMut(usize, usize),
) -> Result<(), String> {
    if let Some(dir) = out.parent() {
        std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    }
    let stop = Arc::new(AtomicBool::new(false));
    let (tell, told) = mpsc::channel::<f32>();
    std::thread::scope(|scope| {
        let stopped = stop.clone();
        let work = scope.spawn(move || {
            convert::to_nwb_zarr(recording, out, stopped, &|done| {
                let _ = tell.send(done);
            })
        });
        loop {
            match told.recv_timeout(LOOK) {
                Ok(done) => progress((done * 1000.0) as usize, 1000),
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            }
            if cancel.is_cancelled() {
                stop.store(true, Ordering::Relaxed);
            }
        }
        work.join().unwrap_or_else(|_| Err("the conversion failed inside dspk".into()))
    })
}
