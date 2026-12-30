//! Sorting as calls of the core: which sorters there are ([`SORTERS_CALL`]), a sort started as a run
//! ([`START`]), the sortings of the folder with what each was made from ([`LIST`]), two of them
//! compared ([`COMPARE`]). The app's Sort screen does the same with the same functions.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::time::Duration;

use dspk_core::{Asked, RunOn, schema_of, write_chains};
use dspk_ops::base::compute::{RUNTIME_ENV, release_device_memory};
use dspk_session::results::{gives_events, processed_path, record_result, written_as};
use dspk_session::session::{RecordingRef, ViewDoc};
use dspk_synapse::curation::sorting::{MATCH_TOLERANCE_MS, SortingData, compare, write_start_sec};
use dspk_synapse::curation::{CURATION_FILE, Curation, apply, unix_now};
use kitchen_client::{AppRun, Caller, Cancel, Documents, Made, Method, Reach, Reply, RuntimeError, Told};
use kitchen_contract::ParamValue;
use schemars::JsonSchema;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::describe::{Described, ParamKind, SORTERS, SorterInfo};
use super::progress::clean;
use super::record::{self, RunRecord};
use super::request::PROBES;
use super::{LaunchError, Launcher, Parameter, SortDone, SortEvent, SortInput, SortRequest, launch, names, programs};
use crate::curation::open::Curations;

pub const SORTERS_CALL: &str = "sorting.sorters";
pub const START: &str = "sorting.start";
pub const LIST: &str = "sorting.list";
pub const COMPARE: &str = "sorting.compare";

/// What synapse keeps for a view is under this name: `{"sorting": path, "runs": [path, …]}`.
pub const PLUGIN: &str = "synapse";

/// Units that agree this much are said to be the same (as the app counts them).
const SAME_UNIT: f32 = 0.8;

/// How often a running sort looks whether it was cancelled.
const LOOK: Duration = Duration::from_millis(200);

/// The sorter programs a core runs. What this computer decides: a request names a sorter only.
pub trait Programs: Send + Sync {
    /// What they say about themselves (a program is started for each).
    ///
    /// # Errors
    ///
    /// Why there is none, said for people.
    fn describe(&self) -> Result<Described, String>;

    /// The program that runs `sorter`.
    fn program(&self, sorter: &str) -> Option<PathBuf>;
}

/// The sorter programs installed here.
pub struct Installed;

impl Programs for Installed {
    fn describe(&self) -> Result<Described, String> {
        super::describe::describe()
    }

    fn program(&self, sorter: &str) -> Option<PathBuf> {
        programs::locate(sorter)
    }
}

/// `sorting.sorters` takes nothing.
#[derive(Debug, Default, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields, default)]
struct SortersAsk {}

#[derive(Debug, Serialize, JsonSchema)]
struct SortersAnswer {
    sorters: Vec<SorterEntry>,
    /// The probes `sorting.start` takes; none: the geometry the recording carries.
    probes: Vec<&'static str>,
    /// Why the installed sorters could not be asked.
    #[serde(skip_serializing_if = "Option::is_none")]
    problem: Option<String>,
}

#[derive(Debug, Serialize, JsonSchema)]
struct SorterEntry {
    /// What `sorting.start` calls it.
    name: String,
    title: String,
    /// Whether it runs here; when not, `dspk sorters install` gets it.
    installed: bool,
    about: String,
    citation: String,
    license: String,
    /// `recording`: it reads the recording as stored and filters it itself. `processed`: it reads
    /// what the view's steps give.
    #[serde(skip_serializing_if = "Option::is_none")]
    reads: Option<&'static str>,
    /// Its parameters by name, each a JSON Schema with its default.
    parameters: BTreeMap<String, Value>,
}

/// The body of `sorting.start`: a view of a session, or a recording.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct StartAsk {
    /// A sorter's name, as `sorting.sorters` lists it.
    sorter: String,
    /// An open session's document id: its view is sorted, and the sorting linked to it.
    #[serde(default)]
    doc: Option<String>,
    /// Which view of `doc`; left out: the view shown.
    #[serde(default)]
    view: Option<String>,
    /// The recording, in place of `doc`, as `sources` names it.
    #[serde(default)]
    recording: Option<PathBuf>,
    /// Which signal of `recording`; left out: the largest electrical one.
    #[serde(default)]
    source: Option<String>,
    /// The parameters away from their defaults, by name.
    #[serde(default)]
    parameters: BTreeMap<String, Value>,
    /// One of `probes`; left out: the geometry the recording carries.
    #[serde(default)]
    probe: Option<String>,
    /// Where the part to sort starts (s).
    #[serde(default)]
    start_sec: Option<f64>,
    /// How long it is (s); left out: to the end.
    #[serde(default)]
    duration_sec: Option<f64>,
    /// What computes: `cpu`, `wgpu`, `cuda`, `hip`; left out: the sorter's own default, a GPU first.
    #[serde(default)]
    device: Option<String>,
    /// Sorts again a part this sorter sorted already; both sortings are kept.
    #[serde(default)]
    again: bool,
}

/// What the record of `sorting.start` says.
#[derive(JsonSchema)]
#[allow(dead_code)]
struct Sorted {
    /// The sorting: open it as a `curation`.
    sorting: String,
    units: u64,
    spikes: u64,
    /// How long the sorter took (s).
    seconds: f64,
}

#[derive(Debug, Default, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields, default)]
struct ListAsk {
    /// Only those made from this recording.
    recording: Option<PathBuf>,
}

#[derive(Debug, Serialize, JsonSchema)]
struct ListAnswer {
    sortings: Vec<SortingEntry>,
}

/// A sorting, and what it was made from; what its record does not say is left out.
#[derive(Debug, Serialize, JsonSchema)]
struct SortingEntry {
    path: String,
    /// When it was started (UTC).
    #[serde(skip_serializing_if = "Option::is_none")]
    started: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    sorter: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    recording: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    source: Option<String>,
    /// The part sorted: `{"start_sec", "end_sec"}` (`end_sec` null: to the end).
    #[serde(skip_serializing_if = "Value::is_null")]
    part: Value,
    /// `raw`: the recording as stored; `processed`: with its view's steps applied.
    #[serde(skip_serializing_if = "Option::is_none")]
    input: Option<String>,
    /// The parameters that were not at their defaults.
    #[serde(skip_serializing_if = "Value::is_null")]
    changed: Value,
    /// Whether somebody saved a curation of it.
    curated: bool,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct CompareAsk {
    /// A sorting, by its path.
    a: PathBuf,
    /// Another of the same recording.
    b: PathBuf,
    /// Spikes this near (ms) are the same.
    #[serde(default = "tolerance")]
    tolerance_ms: f64,
}

fn tolerance() -> f64 {
    MATCH_TOLERANCE_MS
}

#[derive(Debug, Serialize, JsonSchema)]
struct CompareAnswer {
    a: Compared,
    b: Compared,
    /// Each unit of `a` that has spikes in common with `b`, with the unit of `b` nearest to it, the
    /// most alike first.
    matches: Vec<UnitMatch>,
    /// How many of them agree to 0.8 or more.
    agreeing: usize,
    /// What the two runs were asked that differs (empty also when one has no record).
    settings: Vec<Difference>,
}

#[derive(Debug, Serialize, JsonSchema)]
struct Compared {
    path: String,
    units: usize,
    spikes: usize,
}

#[derive(Debug, Serialize, JsonSchema)]
struct UnitMatch {
    a: usize,
    b: usize,
    /// Shared spikes over all spikes of both: 1 is the same unit.
    agreement: f32,
}

#[derive(Debug, Serialize, JsonSchema)]
struct Difference {
    what: String,
    a: String,
    b: String,
}

/// The calls, described.
pub fn methods() -> Vec<Method> {
    let method = |name: &str, summary: &str, changes: bool, takes, gives| Method {
        name: name.into(),
        summary: summary.into(),
        changes,
        // The one that changes something is the one that takes long
        starts_run: changes,
        takes,
        gives,
    };
    vec![
        method(
            SORTERS_CALL,
            "The spike sorters: which are installed here, and the parameters of each with their defaults",
            false,
            schema_of::<SortersAsk>(),
            schema_of::<SortersAnswer>(),
        ),
        method(
            START,
            "Sorts a view of a session, or a recording, with a sorter. The sorting is a new one in results/, linked \
             to the view; the recording is only read",
            true,
            schema_of::<StartAsk>(),
            schema_of::<Sorted>(),
        ),
        method(
            LIST,
            "The sortings in the folder, with the recording, the sorter and the changed parameters of each",
            false,
            schema_of::<ListAsk>(),
            schema_of::<ListAnswer>(),
        ),
        method(
            COMPARE,
            "Two sortings of a recording, as curated now: which unit of the one is which of the other, how much \
             they agree, and what the two runs were asked that differs",
            false,
            schema_of::<CompareAsk>(),
            schema_of::<CompareAnswer>(),
        ),
    ]
}

fn read<T: DeserializeOwned>(method: &str, body: Value) -> Reply<T> {
    // Nothing given is every default
    let body = if body.is_null() { json!({}) } else { body };
    serde_json::from_value(body).map_err(|e| RuntimeError::Invalid(format!("{method}: {e}")))
}

fn answer(value: &impl Serialize) -> Reply<Value> {
    serde_json::to_value(value).map_err(|e| RuntimeError::Io(format!("the answer as JSON: {e}")))
}

/// Answers the calls that do not start a run; `None`: `method` is none of them.
pub fn call(
    asked: &Asked,
    curations: &Curations,
    programs: &dyn Programs,
    method: &str,
    body: Value,
) -> Option<Reply<Value>> {
    Some(match method {
        SORTERS_CALL => read(method, body).and_then(|SortersAsk {}| answer(&sorters(programs))),
        LIST => read(method, body).and_then(|ask| answer(&list(asked, ask)?)),
        COMPARE => read(method, body).and_then(|ask| answer(&compared(asked, curations, ask)?)),
        _ => return None,
    })
}

fn sorters(programs: &dyn Programs) -> SortersAnswer {
    let (described, problem) = match programs.describe() {
        Ok(described) => (described.sorters, None),
        Err(why) => (Vec::new(), Some(why)),
    };
    let missing = SORTERS.iter().filter(|(name, _)| !described.iter().any(|s| s.name == *name));
    let missing: Vec<SorterEntry> = missing
        .map(|(name, title)| SorterEntry {
            name: (*name).into(),
            title: (*title).into(),
            installed: false,
            about: String::new(),
            citation: String::new(),
            license: String::new(),
            reads: None,
            parameters: BTreeMap::new(),
        })
        .collect();
    let there = described.into_iter().map(|s| SorterEntry {
        reads: Some(if s.raw_input { "recording" } else { "processed" }),
        parameters: s.params.iter().map(|p| (p.name.clone(), p.schema())).collect(),
        name: s.name,
        title: s.title,
        installed: true,
        about: s.about,
        citation: s.citation,
        license: s.license,
    });
    SortersAnswer {
        sorters: there.chain(missing).collect(),
        probes: PROBES.iter().filter_map(|(name, _)| *name).collect(),
        problem,
    }
}

fn list(asked: &Asked, ask: ListAsk) -> Reply<ListAnswer> {
    let of = ask.recording.map(|path| asked.path(&path)).transpose()?.map(|path| asked.shown(&path));
    let sortings = asked.files(is_sorting).into_iter().map(|path| entry(asked, &path));
    let sortings = sortings.filter(|s| of.is_none() || s.recording == of).collect();
    Ok(ListAnswer { sortings })
}

/// Whether `path` is a sorting, by its name.
pub fn is_sorting(path: &Path) -> bool {
    path.file_name().is_some_and(|n| n.to_string_lossy().ends_with(".sorting.zarr")) && path.is_dir()
}

fn entry(asked: &Asked, path: &Path) -> SortingEntry {
    let run: Value = record::read(path).and_then(|text| record::parse(&text)).unwrap_or_default();
    let text = |at: &str| run.pointer(at).and_then(Value::as_str).map(str::to_string);
    let project = names::project(path);
    let listed = || {
        let file = kitchen_services::project::ProjectFile::read(&project)?;
        let own = kitchen_services::project::ProjectFile::relative(&project, path);
        let from = file.results.into_iter().find(|r| r.path == own)?.from.into_iter().next()?;
        Some(kitchen_services::project::ProjectFile::resolve(&project, &from))
    };
    let recording = text("/recording/path").map(PathBuf::from).or_else(listed);
    SortingEntry {
        path: asked.shown(path),
        started: text("/id"),
        sorter: text("/sorter"),
        // Where a recording outside the folder is, is not a client's to know: its name says which
        recording: recording.map(|r| match asked.path(&r) {
            Ok(here) => asked.shown(&here),
            Err(_) => r.file_name().unwrap_or_default().to_string_lossy().into_owned(),
        }),
        source: text("/recording/source"),
        part: run.get("part").cloned().unwrap_or_default(),
        input: text("/input"),
        changed: run.get("changed").cloned().unwrap_or_default(),
        curated: path.join(CURATION_FILE).is_file(),
    }
}

/// The sorting at `path` as curated now: with the edits of its open document, else those saved.
fn curated(curations: &Curations, path: &Path) -> Reply<Arc<SortingData>> {
    if let Some(open) = curations.get(path) {
        return Ok(open.now().sorting());
    }
    let sorting = SortingData::load(path).map_err(dspk_core::failed)?;
    let log = Curation::load(path).map_err(dspk_core::failed)?;
    Ok(Arc::new(if log.ops.is_empty() { sorting } else { apply(&sorting, &log.ops) }))
}

fn compared(asked: &Asked, curations: &Curations, ask: CompareAsk) -> Reply<CompareAnswer> {
    if !(ask.tolerance_ms > 0.0 && ask.tolerance_ms <= 10.0) {
        return Err(RuntimeError::Invalid("tolerance_ms is above 0, at most 10".into()));
    }
    let sorting = |path: &Path| -> Reply<PathBuf> {
        let path = asked.path(path)?;
        if is_sorting(&path) {
            return Ok(path);
        }
        Err(RuntimeError::NotFound(format!("{} is not a sorting (see {LIST})", asked.shown(&path))))
    };
    let (a_path, b_path) = (sorting(&ask.a)?, sorting(&ask.b)?);
    let (a, b) = (curated(curations, &a_path)?, curated(curations, &b_path)?);
    if (a.sample_rate - b.sample_rate).abs() > 1e-3 * a.sample_rate {
        return Err(RuntimeError::Invalid(format!(
            "they are of recordings at {} and {} Hz: two sortings of one recording are compared",
            a.sample_rate, b.sample_rate
        )));
    }
    let id = |s: &SortingData, unit: usize| s.units[unit].info.unit_id;
    let matches: Vec<UnitMatch> = compare(&a, &b, ask.tolerance_ms)
        .into_iter()
        .map(|(ua, ub, agreement)| UnitMatch { a: id(&a, ua), b: id(&b, ub), agreement })
        .collect();
    let side = |s: &SortingData, path: &Path| Compared {
        path: asked.shown(path),
        units: s.alive().count(),
        spikes: s.times.len(),
    };
    let settings = record::differences(&a_path, &b_path).unwrap_or_default();
    Ok(CompareAnswer {
        agreeing: matches.iter().filter(|m| m.agreement >= SAME_UNIT).count(),
        a: side(&a, &a_path),
        b: side(&b, &b_path),
        matches,
        settings: settings.into_iter().map(|(what, a, b)| Difference { what, a, b }).collect(),
    })
}

/// The view a sort is asked for, with where to link the sorting.
fn target(asked: &Asked, ask: &StartAsk) -> Reply<(ViewDoc, Option<Link>)> {
    match (&ask.doc, &ask.recording) {
        (Some(doc), None) => {
            if ask.source.is_some() {
                return Err(RuntimeError::Invalid("the view says which signal: `source` goes with `recording`".into()));
            }
            let not_one =
                || RuntimeError::Invalid(format!("{doc} is not a session (doc_open with the kind `session`)"));
            let session = asked.sessions.get(&asked.document(doc)?).ok_or_else(not_one)?.doc();
            let id = ask.view.clone().or_else(|| session.active_view.clone());
            let id = id.ok_or_else(|| RuntimeError::Invalid("the session has no view yet (open_view)".into()))?;
            let view = session.view(&id).ok_or_else(|| {
                let there: Vec<&str> = session.views.iter().map(|v| v.id.as_str()).collect();
                RuntimeError::NotFound(format!("no view {id:?}: there are {}", there.join(", ")))
            })?;
            let link =
                Link { documents: asked.documents.clone(), caller: asked.caller.clone(), doc: doc.clone(), view: id };
            Ok((view.clone(), Some(link)))
        }
        (None, Some(recording)) if ask.view.is_none() => {
            let view = ViewDoc {
                id: "recording".into(),
                drv_id: None,
                name: recording.to_string_lossy().into_owned(),
                recording: RecordingRef {
                    path: recording.clone(),
                    source: ask.source.clone().filter(|s| !s.is_empty()),
                    ..Default::default()
                },
                ops: Vec::new(),
                display: Default::default(),
                plugins: Default::default(),
            };
            Ok((view, None))
        }
        _ => Err(RuntimeError::Invalid(
            "say what to sort: `doc` (a session's id, and its `view`) or `recording` (and its `source`)".into(),
        )),
    }
}

/// The parameters `given` by name, as the program takes them. One that names a file names one the
/// caller may.
fn parameters(asked: &Asked, sorter: &SorterInfo, given: &BTreeMap<String, Value>) -> Reply<Vec<Parameter>> {
    given
        .iter()
        .map(|(name, value)| {
            let param = sorter.params.iter().find(|p| p.name == *name).ok_or_else(|| {
                let there: Vec<&str> = sorter.params.iter().map(|p| p.name.as_str()).collect();
                RuntimeError::Invalid(format!("{} has no parameter {name:?}. It has {}", sorter.name, there.join(", ")))
            })?;
            let mut text = param.text_of(value).map_err(RuntimeError::Invalid)?;
            let free = matches!(param.kind, ParamKind::Text | ParamKind::Auto | ParamKind::List);
            if free && asked.reach == Reach::Clients && text.contains(['/', '\\']) {
                text = asked.path(Path::new(&text))?.to_string_lossy().into_owned();
            }
            Ok(Parameter::new(&param.flag, text))
        })
        .collect()
}

fn seconds(name: &str, value: Option<f64>, least: f64) -> Reply<()> {
    match value {
        Some(v) if !v.is_finite() || v < least => {
            Err(RuntimeError::Invalid(format!("{name} is a number of seconds, {least} or more (got {v})")))
        }
        _ => Ok(()),
    }
}

/// The run `sorting.start` starts.
///
/// # Errors
///
/// What is asked for that cannot be, with what can.
pub fn start(asked: &Asked, programs: &dyn Programs, body: Value) -> Reply<AppRun> {
    let ask: StartAsk = read(START, body)?;
    let on = RunOn::named(ask.device.clone())?;
    seconds("start_sec", ask.start_sec, 0.0)?;
    seconds("duration_sec", ask.duration_sec, 0.001)?;
    if let Some(probe) = &ask.probe
        && !PROBES.iter().any(|(name, _)| *name == Some(probe.as_str()))
    {
        let there: Vec<&str> = PROBES.iter().filter_map(|(name, _)| *name).collect();
        return Err(RuntimeError::Invalid(format!("no probe {probe:?}: one of {}", there.join(", "))));
    }
    let described = programs.describe().map_err(RuntimeError::Unsupported)?;
    let sorter = described.sorters.iter().find(|s| s.name == ask.sorter).ok_or_else(|| {
        let there: Vec<&str> = described.sorters.iter().map(|s| s.name.as_str()).collect();
        RuntimeError::Invalid(format!("no sorter {:?} is installed here: there are {}", ask.sorter, there.join(", ")))
    })?;
    let program = programs
        .program(&sorter.name)
        .ok_or_else(|| RuntimeError::Unsupported(format!("the program of {} is not here", sorter.name)))?;

    let (view, link) = target(asked, &ask)?;
    if view.recording.path.to_string_lossy().contains("://") {
        return Err(RuntimeError::Unsupported("a recording on another server is sorted by that server's core".into()));
    }
    let recording = asked.path(&view.recording.path)?;
    asked.recordings.format(&recording)?;
    let signals = asked.recordings.sources(&recording)?.0;
    if let Some(source) = view.recording.source.as_deref().filter(|s| !signals.iter().any(|there| there.id == *s)) {
        let there: Vec<&str> = signals.iter().map(|s| s.id.as_str()).collect();
        return Err(RuntimeError::Invalid(format!("no signal {source:?}: the recording has {}", there.join(", "))));
    }
    // A sorter that filters itself reads the recording as stored, never the view's output (that
    // would filter it twice); the others read what the view's steps give
    let steps = !sorter.raw_input && view.ops.iter().any(|op| op.enabled);
    let input = if steps {
        if gives_events(&view) {
            return Err(RuntimeError::Invalid(format!(
                "{} ends in `crossings`, which gives events: sort a view of the signal",
                view.id
            )));
        }
        let copy = asked.path(&processed_path(&recording, &view.id))?;
        let source = view.recording.source.as_deref().unwrap_or_default();
        let read = asked.recordings.stored(&recording, source)?;
        if copy.exists() && !written_as(&copy, &view, read.info()) {
            return Err(RuntimeError::Invalid(format!(
                "{} was written with other steps than {} has now: write the view again first (session.write with \
                 `replace`)",
                asked.shown(&copy),
                view.id
            )));
        }
        SortInput::Processed(copy)
    } else {
        SortInput::Raw
    };
    let mut request = SortRequest {
        sorter: sorter.name.clone(),
        recording: recording.clone(),
        source: view.recording.source.clone(),
        input,
        start_sec: ask.start_sec,
        duration_sec: ask.duration_sec,
        probe: ask.probe,
        parameters: parameters(asked, sorter, &ask.parameters)?,
        output: PathBuf::new(),
    };
    let base = names::run_path(request.reads().0, &sorter.name, request.start_sec, request.duration_sec);
    let earlier = names::earlier_run(runs_of(&view), &recording, &base).filter(|_| !ask.again);
    if let Some(earlier) = earlier {
        return Err(RuntimeError::Invalid(format!(
            "{} sorted this part already: {}. Open that one, or sort again with `again` (both are kept)",
            sorter.name,
            asked.shown(&earlier)
        )));
    }
    let started = unix_now();
    request.output = asked.path(&names::stamped(&base, started))?;

    let computes = on.device.clone().or_else(|| std::env::var(RUNTIME_ENV).ok());
    let mut record = RunRecord::of(&request, &described, started, computes.unwrap_or_else(|| "default".into()));
    record.program = Some(program.clone());
    let sort = Sort {
        launcher: Launcher { runtime: on.device.clone(), ..Launcher::new(program) },
        view,
        folder: asked.folder.to_path_buf(),
        recordings: asked.recordings.clone(),
        request,
        record,
        on,
        link,
    };
    let said =
        [("sorter", sorter.name.clone()), ("recording", asked.shown(&recording)), ("view", sort.view.id.clone())];
    let run = AppRun::telling(move |cancel, tell| sort.run(cancel, tell));
    Ok(said.into_iter().fold(run, |run, (name, value)| run.with(name, ParamValue::Text(value))))
}

/// The sortings of `view` made or opened so far.
fn runs_of(view: &ViewDoc) -> Vec<PathBuf> {
    let runs = view.plugins.get(PLUGIN).and_then(|data| data["runs"].as_array());
    runs.into_iter().flatten().filter_map(|p| p.as_str().map(PathBuf::from)).collect()
}

/// The view a sorting is linked to.
struct Link {
    documents: Arc<Documents>,
    caller: Caller,
    doc: String,
    view: String,
}

impl Link {
    /// Shows `sorting` in the view, and keeps it among its runs. A session closed meanwhile finds it
    /// in its project.
    fn to(&self, sorting: &Path) {
        let linked = self.documents.get(&self.doc).and_then(|state| {
            let views = state.body["views"].as_array().cloned().unwrap_or_default();
            let view = views.into_iter().find(|v| v["id"] == self.view.as_str()).unwrap_or_default();
            let mut data = view["plugins"][PLUGIN].clone();
            if !data.is_object() {
                data = json!({});
            }
            let mut runs = data["runs"].as_array().cloned().unwrap_or_default();
            if !runs.contains(&json!(sorting)) {
                runs.push(json!(sorting));
            }
            (data["sorting"], data["runs"]) = (json!(sorting), runs.into());
            let edit = json!({ "command": "set_plugin_data", "view": self.view, "plugin": PLUGIN, "data": data });
            self.documents.apply_by(&self.caller, Reach::Everything, &self.doc, vec![edit], None).map(|_| ())
        });
        if let Err(e) = linked {
            tracing::warn!("{} was not linked to its view: {e}", sorting.display());
        }
    }
}

/// A sort, ready to run.
struct Sort {
    launcher: Launcher,
    request: SortRequest,
    record: RunRecord,
    view: ViewDoc,
    folder: PathBuf,
    recordings: Arc<dspk_core::Recordings>,
    on: RunOn,
    link: Option<Link>,
}

/// The parts of a run's progress, in thousandths: the processed copy when it is written first, the
/// sort.
const WHOLE: usize = 1000;

impl Sort {
    fn run(self, cancel: &Cancel, tell: &mut dyn FnMut(Told)) -> Result<Made, String> {
        let output = self.request.output.clone();
        if output.exists() {
            return Err(format!("{} is there already: start it again in a minute", output.display()));
        }
        if let Some(dir) = output.parent() {
            std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        }
        let mut before = 0;
        if let SortInput::Processed(copy) = &self.request.input
            && !copy.exists()
        {
            before = WHOLE;
            let chains = [(self.view.clone(), copy.clone())];
            tell(Told::Doing("writing the processed recording".into()));
            write_chains(&self.recordings, &chains, &self.on, cancel, &mut |done, pieces| {
                tell(Told::Pieces { done: WHOLE * done / pieces.max(1), pieces: 2 * WHOLE });
            })?;
            record_result(&self.request.recording, copy, "processed");
            // The sorter is another program: it finds the GPU's memory free
            release_device_memory();
        }
        let done = {
            let _gpu = self.on.take()?;
            sorted(&self.launcher, &self.request, cancel, &mut |told| {
                tell(match told {
                    Told::Pieces { done, .. } => Told::Pieces { done: before + done, pieces: before + WHOLE },
                    told => told,
                });
            })
        };
        let done = match done {
            Ok(done) if output.is_dir() => done,
            Ok(_) => return Err(format!("{} ended without writing a sorting", self.request.sorter)),
            Err(why) => {
                // What a stopped sorter leaves is not a sorting
                let _ = std::fs::remove_dir_all(&output);
                return Err(why);
            }
        };
        if let Some(start) = self.request.start_sec {
            write_start_sec(&output, start).map_err(|e| format!("{}: {e}", output.display()))?;
        }
        self.record.write_identified(&output);
        record_result(&self.request.recording, &output, "sorting");
        if let Some(link) = &self.link {
            link.to(&output);
        }
        let shown = output.strip_prefix(&self.folder).unwrap_or(&output).to_string_lossy().into_owned();
        let made = Made::nothing().with("sorting", shown);
        Ok(made.with("units", done.units).with("spikes", done.spikes).with("seconds", done.seconds))
    }
}

/// Runs the sorter on a thread of its own, so that this one hears of a cancel while the program says
/// nothing. `told` hears its stages, what it does, its log, and how far it is in thousandths.
fn sorted(
    launcher: &Launcher,
    request: &SortRequest,
    cancel: &Cancel,
    told: &mut dyn FnMut(Told),
) -> Result<SortDone, String> {
    let stop = AtomicBool::new(false);
    let (tell, heard) = mpsc::channel::<Told>();
    let ended = std::thread::scope(|scope| {
        let stop = &stop;
        let work = scope.spawn(move || {
            // The stage last told of
            let mut stage = 0;
            let mut on_event = |event: SortEvent| {
                let say = |told: Told| drop(tell.send(told));
                match event {
                    SortEvent::Progress(p) => {
                        if p.step > 0 && p.step != stage {
                            stage = p.step;
                            say(Told::Stage { step: p.step as usize, steps: p.steps as usize, name: p.stage.clone() });
                        }
                        say(Told::Doing(p.text()));
                        if let Some(done) = p.fraction() {
                            say(Told::Pieces { done: (f64::from(done) * WHOLE as f64) as usize, pieces: WHOLE });
                        }
                    }
                    SortEvent::Error(message) => say(Told::Log(message)),
                    SortEvent::Log(line) => clean(&line).for_each(|line| say(Told::Log(line))),
                    SortEvent::Done(_) => {}
                }
            };
            launch(launcher, request, &mut on_event, stop)
        });
        loop {
            match heard.recv_timeout(LOOK) {
                Ok(said) => told(said),
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            }
            if cancel.is_cancelled() {
                stop.store(true, Ordering::Relaxed);
            }
        }
        work.join()
    });
    match ended.map_err(|_| "the sort failed inside dspk".to_string())? {
        Ok(ended) => {
            ended.by_answer()?;
            Ok(ended.answer.and_then(Result::ok).unwrap_or_default())
        }
        Err(LaunchError::Start(e)) => Err(format!("{} did not start: {e}", launcher.program.display())),
        Err(LaunchError::Wait(e)) => Err(format!("{}: {e}", launcher.program.display())),
        Err(LaunchError::Cancelled) => Err("cancelled".into()),
    }
}

// The stand-in sorter is a shell script
#[cfg(all(test, unix))]
mod tests;
