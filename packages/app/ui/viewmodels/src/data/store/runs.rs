//! The runs of the open project's core ([`crate::data::core`]) as the app's job: one the app starts
//! ([`Store::start_run_on`]), and one somebody else did (an agent, a script). Both show in the
//! status bar and on the graph's nodes, and are cancelled there, as the app's own jobs are
//! ([`super::running`]); they are heard of, never looked for.

use dspk_core::Core;
use kitchen_client::{Answer, Change, Reply, Request, RunOf, RunState, Runtime as _, Told};
use kitchen_contract::{ParamValue, RunRecord, RunStatus};
use serde_json::Value;

use super::project_session::caller;
use super::*;

/// The call that writes views of a session.
pub(super) const WRITE: &str = "session.write";

/// A run for the app to start.
pub struct RunStart {
    /// The core's call that starts it.
    pub method: &'static str,
    /// What the call is given.
    pub body: Value,
    /// What it does, in the progress line of a run that does not say (`Writing a.zarr`).
    pub doing: String,
    /// Where its record's metrics name the file it made: a JSON pointer.
    pub made: &'static str,
}

/// What is known of the runs of the open project.
#[derive(Default)]
pub(super) struct Heard {
    /// The one that is the app's job.
    shown: Option<Shown>,
    /// Those in progress that are not, the first one first.
    others: Vec<(String, RunState)>,
    open: Option<Following>,
    /// The project left while the run shown is one of its.
    left: Option<Following>,
}

/// Hears of the runs of `core`.
struct Following {
    core: Core,
    _task: Task<()>,
}

struct Shown {
    core: Core,
    /// `None`: the core has not said yet which it is.
    run: Option<String>,
    /// What was heard of runs before it did.
    held: Vec<(String, RunState)>,
    cancel: Cancel,
    send: Box<dyn Fn(JobMessage) + Send + Sync>,
    doing: String,
    made: Option<&'static str>,
    /// What it says it does now, and how much of what it told was seen.
    said: Option<String>,
    seen: u64,
}

fn same(a: &Core, b: &Core) -> bool {
    Arc::ptr_eq(a.local(), b.local())
}

/// `run` in the list of runs in progress is now `state`.
fn note(runs: &mut Vec<(String, RunState)>, run: String, state: RunState) {
    match runs.iter_mut().find(|(there, _)| *there == run) {
        Some(at) => at.1 = state,
        None => runs.push((run, state)),
    }
}

impl Store {
    /// Whether a run of the core can read `recording`: the session is a project's, and a format of
    /// the core knows the file (one that only a plugin of the app reads does not).
    pub fn runs_in_core(&self, recording: &Path) -> bool {
        self.projects.session.as_ref().is_some_and(|s| s.core.recordings().format(recording).is_ok())
    }

    /// The id of the open project's session in its core, for the body of a [`RunStart`].
    pub fn session_id(&self) -> Option<&str> {
        self.projects.session.as_ref().map(|s| s.doc())
    }

    /// [`Self::start_job_on`], for a run of the open project's core: it starts once the edits made so
    /// far are in the session. `false` without a core, and when another job is running.
    pub fn start_run_on(
        &mut self,
        nodes: impl IntoIterator<Item = String>,
        label: impl Into<String>,
        start: RunStart,
        done: impl FnOnce(&mut Self, PathBuf, &mut Context<Self>) + 'static,
        cx: &mut Context<Self>,
    ) -> bool {
        let Some(core) = self.projects.session.as_ref().map(|s| s.core.clone()) else { return false };
        let RunStart { method, body, doing, made } = start;
        let (cancel, mut shown) = (Cancel::default(), None);
        let started = self.start_job_on(
            nodes,
            label,
            |send| {
                shown = Some(Shown::new(core, cancel.clone(), send, doing, Some(made)));
                cancel
            },
            done,
            cx,
        );
        if started {
            self.projects.runs.shown = shown;
            let request = Request::AppCall { method: method.into(), body };
            self.ask_session(|_| request, |s, answer, cx| s.run_started(answer, cx), cx);
        }
        started
    }

    /// The core said which run started, or why none did.
    fn run_started(&mut self, answer: Reply<Answer>, cx: &mut Context<Self>) {
        let Some(shown) = self.projects.runs.shown.as_mut().filter(|shown| shown.run.is_none()) else { return };
        let run = match answer {
            Ok(Answer::AppAnswer { body }) => {
                body["run"].as_str().map(str::to_string).ok_or_else(|| "no run started".to_string())
            }
            Ok(_) => Err("no run started".to_string()),
            Err(e) => Err(e.to_string()),
        };
        let core = shown.core.clone();
        let held = std::mem::take(&mut shown.held);
        match run {
            Ok(run) => {
                shown.is(run);
            }
            Err(why) => {
                (shown.send)(JobMessage::Failed(why));
                self.run_over(cx);
            }
        }
        for (run, state) in held {
            self.run_told(&core, run, state, cx);
        }
    }

    /// Hears of the runs of `core`, the open project's from now on.
    pub(super) fn follow_runs_of(&mut self, core: &Core, cx: &mut Context<Self>) {
        let runs = &mut self.projects.runs;
        runs.others.clear();
        // Back in the project whose run is shown: it is heard of already
        if let Some(left) = runs.left.take_if(|left| same(&left.core, core)) {
            runs.open = Some(left);
            return;
        }
        let (mut events, of) = (core.local().watch_runs(), core.clone());
        let task = cx.spawn(async move |this, cx| {
            while let Some(event) = events.next().await {
                let told = this.update(cx, |s, cx| match event.change {
                    Change::Run { run, state } => s.run_told(&of, run, state, cx),
                    Change::Missed { .. } => s.runs_missed(&of, cx),
                    _ => {}
                });
                if told.is_err() {
                    return;
                }
            }
        });
        self.projects.runs.open = Some(Following { core: core.clone(), _task: task });
    }

    /// The project of `core` is left. True: the app shows a run of it, which goes on.
    pub(super) fn leave_runs(&mut self, core: &Core) -> bool {
        let runs = &mut self.projects.runs;
        runs.others.clear();
        let open = runs.open.take();
        let stays = runs.shown.as_ref().is_some_and(|shown| same(&shown.core, core));
        if stays {
            runs.left = open;
        }
        stays
    }

    fn run_told(&mut self, core: &Core, run: String, state: RunState, cx: &mut Context<Self>) {
        let runs = &mut self.projects.runs;
        if let Some(shown) = runs.shown.as_mut().filter(|shown| same(&shown.core, core)) {
            match &shown.run {
                // Ours or somebody else's: known once the core answers
                None => return note(&mut shown.held, run, state),
                Some(ours) if *ours == run => return self.show_run(state, cx),
                Some(_) => {}
            }
        }
        if !runs.open.as_ref().is_some_and(|open| same(&open.core, core)) {
            return;
        }
        if matches!(state, RunState::Ended { .. }) {
            runs.others.retain(|(there, _)| *there != run);
        } else {
            note(&mut runs.others, run, state);
        }
        self.show_next_run(cx);
    }

    /// Some of what was told was left out: where the run shown is, asked.
    fn runs_missed(&mut self, core: &Core, cx: &mut Context<Self>) {
        let runs = &mut self.projects.runs;
        runs.others.clear();
        let shown = runs.shown.as_ref().filter(|shown| same(&shown.core, core));
        let Some(run) = shown.and_then(|shown| shown.run.clone()) else { return };
        if let Ok(Answer::Run { state }) = core.local().call(&caller(), Request::RunWatch { run }) {
            self.show_run(state, cx);
        }
    }

    /// The first run in progress of somebody else is the app's job, unless it has one.
    pub(super) fn show_next_run(&mut self, cx: &mut Context<Self>) {
        let runs = &mut self.projects.runs;
        if self.job.is_some() || runs.shown.is_some() || runs.others.is_empty() {
            return;
        }
        let Some(core) = runs.open.as_ref().map(|open| open.core.clone()) else { return };
        let (run, state) = runs.others.remove(0);
        let Some(of) = core.local().run_of(&run) else { return };
        let nodes = self.nodes_named(&of);
        let (cancel, mut shown) = (Cancel::default(), None);
        self.start_job_on(
            nodes,
            label_of(&of),
            |send| {
                let mut theirs = Shown::new(core, cancel.clone(), send, "Working".into(), None);
                theirs.is(run);
                shown = Some(theirs);
                cancel
            },
            |_, _, _| {},
            cx,
        );
        self.projects.runs.shown = shown;
        self.show_run(state, cx);
    }

    /// The graph's nodes a run was asked for by name; a write runs all it is made from.
    fn nodes_named(&self, of: &RunOf) -> Vec<String> {
        let texts = of.params.values().filter_map(|value| match value {
            ParamValue::Text(text) => Some(text),
            _ => None,
        });
        let names = texts.flat_map(|text| text.split(", ")).filter(|name| self.doc.graph.node(name).is_some());
        if of.op == WRITE {
            names.flat_map(|id| self.chain_nodes(id)).collect()
        } else {
            names.map(String::from).collect()
        }
    }

    /// Where the run shown is, and what it said since.
    fn show_run(&mut self, state: RunState, cx: &mut Context<Self>) {
        let Some(shown) = &mut self.projects.runs.shown else { return };
        let Some(run) = &shown.run else { return };
        let (told, seen) = shown.core.local().told(run, shown.seen);
        shown.seen = seen;
        for told in told {
            match told {
                Told::Stage { step, steps, name } => (shown.send)(JobMessage::Stage { step, steps, name }),
                Told::Log(line) => (shown.send)(JobMessage::Log(line)),
                Told::Doing(line) => shown.said = Some(line),
                Told::Pieces { .. } => {}
            }
        }
        match state {
            RunState::Queued => {}
            RunState::Running { done, pieces } => {
                let fraction = (pieces > 0).then(|| done as f32 / pieces as f32);
                let line = match (&shown.said, fraction) {
                    (Some(said), _) => said.clone(),
                    (None, Some(f)) => format!("{} · {:.0} %", shown.doing, f * 100.0),
                    (None, None) => shown.doing.clone(),
                };
                (shown.send)(JobMessage::Progress(line, fraction));
            }
            RunState::Ended { record } => {
                (shown.send)(match &record.status {
                    RunStatus::Succeeded => JobMessage::Done(made_by(&shown.core, &record, shown.made)),
                    RunStatus::Failed { why } => JobMessage::Failed(why.clone()),
                    RunStatus::Cancelled => JobMessage::Failed("Cancelled".into()),
                });
                if shown.made.is_none() && record.status == RunStatus::Succeeded {
                    // The events somebody found again are in the table shown
                    let tables = event_tables_of(&shown.core, &record);
                    self.read_tables(tables, |_, _| {}, cx);
                }
                self.run_over(cx);
            }
        }
    }

    /// The run shown is over. What the project it is of waited for, when that was left, is done.
    fn run_over(&mut self, cx: &mut Context<Self>) {
        let runs = &mut self.projects.runs;
        let Some(shown) = runs.shown.take() else { return };
        if runs.left.take_if(|left| same(&left.core, &shown.core)).is_some() {
            self.close_left_in(&shown.core, cx);
        }
    }
}

impl Shown {
    fn new(
        core: Core,
        cancel: Cancel,
        send: Box<dyn Fn(JobMessage) + Send + Sync>,
        doing: String,
        made: Option<&'static str>,
    ) -> Self {
        Self { core, run: None, held: Vec::new(), cancel, send, doing, made, said: None, seen: 0 }
    }

    /// It is `run`: the job's cancel cancels it, at once when that was pressed before.
    fn is(&mut self, run: String) {
        self.run = Some(run.clone());
        let core = self.core.clone();
        self.cancel.then(move || {
            if let Err(e) = core.local().call(&caller(), Request::RunCancel { run }) {
                tracing::warn!("not cancelled: {e}");
            }
        });
    }
}

/// The call `op` in words, for the ones that take long.
fn doing(op: &str) -> &str {
    match op {
        "sorting.start" => "Sorting",
        "session.write" => "Writing",
        "recording.convert" => "Converting",
        op => op,
    }
}

/// A run of somebody else, for people: `Sorting rec.bin kilosort4 (Ana, mcp)`.
fn label_of(of: &RunOf) -> String {
    let texts = of.params.values().filter_map(|value| match value {
        ParamValue::Text(text) if !text.is_empty() => Some(text.as_str()),
        _ => None,
    });
    let what: Vec<&str> = std::iter::once(doing(&of.op)).chain(texts).collect();
    format!("{} ({}, {})", what.join(" "), of.caller.by, of.caller.via)
}

/// The file a run made: what `at` points to in its metrics, else the first file they name; the
/// project's folder when there is none.
fn made_by(core: &Core, record: &RunRecord, at: Option<&str>) -> PathBuf {
    let metrics = serde_json::to_value(&record.metrics).unwrap_or_default();
    let named = match at {
        Some(at) => metrics.pointer(at).and_then(Value::as_str).map(|path| core.folder().join(path)),
        None => first_file(core.folder(), &metrics),
    };
    named.unwrap_or_else(|| core.folder().to_path_buf())
}

fn first_file(folder: &Path, value: &Value) -> Option<PathBuf> {
    match value {
        Value::String(text) if !text.is_empty() => Some(folder.join(text)).filter(|path| path.exists()),
        Value::Array(items) => items.iter().find_map(|item| first_file(folder, item)),
        Value::Object(fields) => fields.values().find_map(|field| first_file(folder, field)),
        _ => None,
    }
}

/// The event tables a write made.
fn event_tables_of(core: &Core, record: &RunRecord) -> Vec<PathBuf> {
    let written = record.metrics.get("written").and_then(Value::as_array).into_iter().flatten();
    let tables = written.filter(|file| file["kind"] == "events").filter_map(|file| file["path"].as_str());
    tables.map(|path| core.folder().join(path)).collect()
}
