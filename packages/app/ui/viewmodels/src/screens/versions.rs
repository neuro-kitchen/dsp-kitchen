//! A step whose operation has a newer version than the one it was made with: which steps have one,
//! and the comparison of both on a short part of the user's own recording. The comparison is a run
//! of the project's core (`session.compare_version`): it computes off the UI thread, is heard of and
//! can be cancelled. Nothing changes until the user takes the version, an edit like any other.

use dspk_core::Core;
pub use dspk_core::{ComparedChannel, Comparison};
use dspk_session::command::SessionCommand;
use dspk_session::versions::{Update, updates};
use gpui_kit::{AppContext as _, Context, Entity, Subscription};
use kitchen_client::{Answer, Caller, Change, Events, Reply, Request, RunState, Runtime as _, RuntimeError};
use kitchen_contract::{RunRecord, RunStatus};
use serde_json::{Value, json};

use crate::data::core;
use crate::data::store::{AppEvent, Store};

/// The call that compares two versions of a step.
const COMPARE: &str = "session.compare_version";

/// `[min, max]` per column of a trace; `None` where nothing is finite.
pub type Columns = Vec<Option<[f32; 2]>>;

/// The steps of the session with a newer version, and the comparison that is open.
pub struct VersionsVm {
    store: Entity<Store>,
    updates: Vec<Update>,
    open: Option<Open>,
    /// How many comparisons were asked for: the answer of one closed since is told by it.
    asked: u64,
    _sub: Subscription,
}

/// The comparison that is open.
pub struct Open {
    pub update: Update,
    pub state: Comparing,
    /// The channel drawn, by its place among those compared.
    pub channel: usize,
    /// Why the version was not taken.
    pub refused: Option<String>,
    run: Option<(Core, String)>,
}

/// How far a comparison is.
pub enum Comparing {
    /// Computing: the part done (0 to 1).
    Working(f32),
    Done(Box<Comparison>),
    /// It could not be made, and why. The version can be taken all the same.
    Failed(String),
}

impl VersionsVm {
    pub fn new(store: Entity<Store>, cx: &mut Context<Self>) -> Self {
        let sub = cx.subscribe(&store, |vm, store, event: &AppEvent, cx| {
            if matches!(event, AppEvent::Document(_) | AppEvent::RecordingChanged) {
                let now = updates(&store.read(cx).doc);
                if now != vm.updates {
                    vm.updates = now;
                    cx.notify();
                }
            }
        });
        let updates = updates(&store.read(cx).doc);
        Self { store, updates, open: None, asked: 0, _sub: sub }
    }

    /// The newer version of `step`, when there is one.
    pub fn update_of(&self, step: &str) -> Option<&Update> {
        self.updates.iter().find(|update| update.step == step)
    }

    /// The comparison that is open.
    pub fn open(&self) -> Option<&Open> {
        self.open.as_ref()
    }

    /// Opens the comparison of `step` with its newest version, in the view the user is on when it
    /// has the step.
    pub fn compare(&mut self, step: &str, cx: &mut Context<Self>) {
        let Some(update) = self.update_of(step).cloned() else { return };
        self.close(cx);
        let store = self.store.read(cx);
        let shown = store.active_view().map(|view| view.id.clone()).filter(|id| update.views.contains(id));
        let asked = store
            .session_id()
            .map(|doc| json!({ "doc": doc, "step": update.step, "version": update.newest, "view": shown }));
        let state = match (asked, core::current()) {
            (Some(body), Some(core)) => {
                self.start(core, body, cx);
                Comparing::Working(0.0)
            }
            _ => Comparing::Failed(
                "There is no comparison here: the recording is not in a project of this computer.".into(),
            ),
        };
        self.open = Some(Open { update, state, channel: 0, refused: None, run: None });
        cx.notify();
    }

    fn start(&mut self, core: Core, body: Value, cx: &mut Context<Self>) {
        let ours = self.asked;
        let starting = cx.background_spawn({
            let core = core.clone();
            async move { started(&core, body) }
        });
        cx.spawn(async move |this, cx| {
            let (run, mut events) = match starting.await {
                Ok(started) => started,
                Err(e) => {
                    let _ = this.update(cx, |vm, cx| vm.set(ours, Comparing::Failed(e.to_string()), cx));
                    return;
                }
            };
            let wanted = this.update(cx, |vm, _| vm.is_run(ours, &core, &run)).unwrap_or(false);
            if !wanted {
                return cancel(&core, run);
            }
            while let Some(event) = events.next().await {
                let state = match event.change {
                    Change::Run { run: of, state } if of == run => state,
                    // Some of what was told was left out: asked
                    Change::Missed { .. } => match core.local().call(&caller(), Request::RunWatch { run: run.clone() })
                    {
                        Ok(Answer::Run { state }) => state,
                        _ => continue,
                    },
                    _ => continue,
                };
                let (state, over) = match state {
                    RunState::Queued => continue,
                    RunState::Running { done, pieces } => {
                        (Comparing::Working(done as f32 / pieces.max(1) as f32), false)
                    }
                    RunState::Ended { record } => (ended(&record), true),
                };
                // One closed meanwhile is cancelled already: its end is still to come
                if this.update(cx, |vm, cx| vm.set(ours, state, cx)).is_err() || over {
                    return;
                }
            }
        })
        .detach();
    }

    /// The comparison `asked` is the run `run`; false: it was closed before.
    fn is_run(&mut self, asked: u64, core: &Core, run: &str) -> bool {
        let Some(open) = self.open.as_mut().filter(|_| self.asked == asked) else { return false };
        open.run = Some((core.clone(), run.to_string()));
        true
    }

    fn set(&mut self, asked: u64, state: Comparing, cx: &mut Context<Self>) {
        let Some(open) = self.open.as_mut().filter(|_| self.asked == asked) else { return };
        if let Comparing::Done(found) = &state {
            // The channel where they differ the most
            let at = found.difference.largest_at.as_ref();
            let place = at.and_then(|at| found.channels.iter().position(|c| c.channel == at.channel));
            open.channel = place.unwrap_or(0);
        }
        if !matches!(state, Comparing::Working(_)) {
            open.run = None;
        }
        open.state = state;
        cx.notify();
    }

    /// Draws the channel at `place` among those compared.
    pub fn show_channel(&mut self, place: usize, cx: &mut Context<Self>) {
        if let Some(open) = &mut self.open {
            open.channel = place;
            cx.notify();
        }
    }

    /// Closes the comparison: the step keeps its version. One still computing is cancelled.
    pub fn close(&mut self, cx: &mut Context<Self>) {
        self.asked += 1;
        let Some(open) = self.open.take() else { return };
        if let Some((core, run)) = open.run {
            cancel(&core, run);
        }
        cx.notify();
    }

    /// Takes the newer version: an edit of the session, undone like any other.
    pub fn take(&mut self, cx: &mut Context<Self>) {
        let Some(open) = &mut self.open else { return };
        let command = SessionCommand::TakeVersion { step: open.update.step.clone(), version: Some(open.update.newest) };
        match self.store.update(cx, |store, cx| store.execute(command, cx)) {
            Ok(_) => self.close(cx),
            Err(e) => {
                open.refused = Some(e.to_string());
                cx.notify();
            }
        }
    }
}

fn caller() -> Caller {
    Caller::new(kitchen_shell::people::who(), "app")
}

/// Starts the comparison `body` asks for: its run, and what is told of runs since before it
/// (blocking).
fn started(core: &Core, body: Value) -> Reply<(String, Events)> {
    let events = core.local().watch_runs();
    match core.local().call(&caller(), Request::AppCall { method: COMPARE.into(), body })? {
        Answer::AppAnswer { body } => {
            let run = body["run"].as_str().ok_or_else(|| RuntimeError::Invalid("no run started".into()))?;
            Ok((run.to_string(), events))
        }
        other => Err(RuntimeError::Invalid(format!("not a run: {other:?}"))),
    }
}

fn cancel(core: &Core, run: String) {
    if let Err(e) = core.local().call(&caller(), Request::RunCancel { run }) {
        tracing::warn!("not cancelled: {e}");
    }
}

/// What the record of a comparison says.
fn ended(record: &RunRecord) -> Comparing {
    match &record.status {
        RunStatus::Succeeded => {
            let found = serde_json::to_value(&record.metrics).and_then(serde_json::from_value::<Comparison>);
            found.map_or_else(|e| Comparing::Failed(e.to_string()), |found| Comparing::Done(Box::new(found)))
        }
        RunStatus::Failed { why } => Comparing::Failed(why.clone()),
        RunStatus::Cancelled => Comparing::Failed("The comparison was cancelled.".into()),
    }
}

/// The lowest and highest value of both traces of `channel`; `None`: nothing in it is finite.
pub fn range_of(channel: &ComparedChannel) -> Option<(f32, f32)> {
    let all = channel.pinned.iter().chain(&channel.other).flatten();
    all.fold(None, |range, [lo, hi]| {
        let (a, b) = range.unwrap_or((*lo, *hi));
        Some((a.min(*lo), b.max(*hi)))
    })
}

/// The largest size in `columns`: a difference is drawn from minus it to it.
pub fn size_of(columns: &Columns) -> f32 {
    columns.iter().flatten().fold(0.0, |size, [lo, hi]| size.max(lo.abs()).max(hi.abs()))
}

/// `columns` with each reaching the one before it, so that they draw as one line.
pub fn joined(columns: &Columns) -> Columns {
    let mut before: Option<[f32; 2]> = None;
    let join = |column: &Option<[f32; 2]>| {
        let whole = match (*column, before) {
            (Some([lo, hi]), Some([a, b])) => Some([lo.min(b), hi.max(a)]),
            (column, _) => column,
        };
        before = *column;
        whole
    };
    columns.iter().map(join).collect()
}

/// `value` with three figures or so, and its `unit`.
pub fn number(value: f64, unit: &str) -> String {
    let size = value.abs();
    let text = if size == 0.0 {
        "0".to_string()
    } else if (1e-3..1e5).contains(&size) {
        format!("{value:.*}", (2 - size.log10().floor() as i32).max(0) as usize)
    } else {
        format!("{value:.2e}")
    };
    if unit.is_empty() { text } else { format!("{text} {unit}") }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn columns_are_joined_to_the_one_before() {
        let columns = vec![Some([0.0, 1.0]), Some([3.0, 4.0]), None, Some([-1.0, -1.0]), Some([-3.0, -2.0])];
        let line = [Some([0.0, 1.0]), Some([1.0, 4.0]), None, Some([-1.0, -1.0]), Some([-3.0, -1.0])];
        assert_eq!(joined(&columns), line);
        assert_eq!(size_of(&columns), 4.0);
        let channel =
            ComparedChannel { channel: 3, pinned: columns, other: vec![Some([9.0, 9.5])], difference: vec![] };
        assert_eq!(range_of(&channel), Some((-3.0, 9.5)));
    }

    #[test]
    fn numbers_are_short() {
        assert_eq!(number(0.0, "uV"), "0 uV");
        assert_eq!(number(12.3456, "uV"), "12.3 uV");
        assert_eq!(number(-0.012345, ""), "-0.0123");
        assert_eq!(number(1234.4, ""), "1234");
        assert_eq!(number(0.0000123, "V"), "1.23e-5 V");
    }
}
