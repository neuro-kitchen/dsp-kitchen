//! The app's shared state, as one entity: the open recording, the timeline every view follows,
//! the channel selection of each source, the workspace shown, recent files and the status line.
//! Changes go through its methods, which emit the [`AppEvent`] they caused (never a blanket
//! `notify`); view models subscribe to the events they show.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;
use web_time::Instant;

use gpui_kit::{AppContext as _, Context, EventEmitter, Task};

use crate::data::jobs::{self, Cancel, JobMessage};
use crate::data::preferences::Session;
use crate::data::recording::processed::{Made, ProcessedChains, ProcessedSignal};
use crate::data::recording::{Dataset, SourceSet, SpikeEventStore};
use crate::navigation::route::Workspace;
use crate::screens::explore::trace::view::parse_channel_ranges;
use crate::ui::theme::palette::Palette;
use dspk::view::{Progress, SignalBackend};
use dspk_session::command::{Changed, CommandError, SessionCommand, apply};
use dspk_session::session::{RecordingRef, SessionDoc, Show, ViewDoc};
use dspk_session::timeline::TimelineState;

mod convert;
pub use convert::ConvertOffer;
mod document;
#[cfg(not(target_family = "wasm"))]
mod project_session;
mod recordings;
mod running;
#[cfg(not(target_family = "wasm"))]
mod runs;
mod settings;
mod timeline;
mod videos;
mod views;
#[cfg(not(target_family = "wasm"))]
pub use runs::RunStart;
pub use videos::VIDEO_KIND;
#[cfg(not(target_family = "wasm"))]
pub use videos::videos_of;

/// Changes of the session that can be undone.
const UNDO_DEPTH: usize = 200;
/// Playback clock period.
const TICK: Duration = Duration::from_millis(16);
/// How often the session document file is checked for edits made outside the app (an agent).
const DOCUMENT_POLL: Duration = Duration::from_millis(500);

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AppEvent {
    /// A recording was opened (or closed): views start over.
    RecordingChanged,
    /// A recording was loaded beside the open one (its views can be added).
    RecordingLoaded(PathBuf),
    /// The visible time window moved (views redraw).
    WindowMoved,
    /// The playhead, play state, loop or speed changed (overlays and transport only).
    PlaybackChanged,
    /// The channel selection of a source changed.
    SelectionChanged(String),
    WorkspaceChanged,
    /// Plot colours changed (theme or "dark plots"): views redraw.
    PaletteChanged,
    /// `settings.toml` was edited outside the app: the look is applied again.
    SettingsChanged,
    /// More of a source's min/max pyramid is built (views of it that drew empty columns redraw).
    PyramidProgress(String),
    /// The status line or the recent list changed.
    Status,
    /// The session document changed (by the UI or from its file): what changed.
    Document(Changed),
    /// A channel (or an op of the active view) was picked: the Processing panel follows.
    Picked,
    /// A job started, progressed or ended (status bar, panels).
    JobChanged,
    /// The convert offer for the open recording changed (Explore's banner).
    ConvertOffer,
    /// "Which recording?" was asked, answered or dismissed ([`Store::open_choice`]).
    OpenChoice,
    /// A plugin's own state changed (its panel redraws).
    PluginChanged,
    /// A floating window opened or closed.
    Floating,
    /// User asked to export the active Curation sorting to Phy from the top Export menu.
    ExportPhy,
    /// The open recording's videos changed ([`Store::videos`]).
    VideosChanged,
    /// Show the document `name` in Code (a plugin's, from `code_documents`: `runs/<run>.json`).
    OpenInCode(String),
}

/// A floating window over the workspace.
#[derive(Debug, Clone, PartialEq)]
pub enum Floating {
    /// What is known about a recording's source.
    Metadata { path: PathBuf, source: String },
    /// An epoch to save (new or edited).
    Epoch(dspk_session::epoch::EpochDoc),
}

/// Work running for the UI (one at a time): what it is, how far, how to stop it.
pub struct RunningJob {
    pub label: String,
    pub fraction: Option<f32>,
    pub line: String,
    pub cancel: Cancel,
    /// When it started.
    pub started: Instant,
    /// The stages the program named so far (stage 1 first), and how many it has
    /// (`--progress json`; empty: it does not say).
    pub stages: Vec<String>,
    pub steps: usize,
    /// The program's last lines (at most [`RunningJob::LOG_LINES`]).
    pub log: std::collections::VecDeque<String>,
    /// Its entry in the frame's job list (kitchen-shell): the status bar shows it with a cancel
    /// button; it ends when this does.
    pub shell_job: Option<kitchen_shell::jobs::JobHandle>,
}

impl RunningJob {
    /// Lines kept for Show log.
    pub const LOG_LINES: usize = 400;

    /// A job just started.
    pub fn new(label: String, cancel: Cancel, shell_job: Option<kitchen_shell::jobs::JobHandle>) -> Self {
        Self {
            label,
            fraction: None,
            line: String::new(),
            cancel,
            started: Instant::now(),
            stages: Vec::new(),
            steps: 0,
            log: std::collections::VecDeque::new(),
            shell_job,
        }
    }

    /// Seconds left, from the time so far and the fraction done (`None` before 2 % or 5 s).
    pub fn seconds_left(&self) -> Option<u64> {
        let f = self.fraction?;
        let spent = self.started.elapsed().as_secs_f32();
        (f > 0.02 && spent > 5.0 && f < 1.0).then(|| (spent * (1.0 - f) / f).round() as u64)
    }

    /// The fraction of the current stage (stages count equally, as the program's fraction does).
    pub fn stage_fraction(&self) -> Option<f32> {
        let (f, n) = (self.fraction?, self.steps);
        (n > 0 && !self.stages.is_empty()).then(|| (f * n as f32 - (self.stages.len() - 1) as f32).clamp(0.0, 1.0))
    }

    fn push_log(&mut self, line: String) {
        if self.log.len() == Self::LOG_LINES {
            self.log.pop_front();
        }
        self.log.push_back(line);
    }

    /// Takes in a stage or log message (the others are handled by the store).
    pub fn take(&mut self, m: &JobMessage) {
        match m {
            JobMessage::Stage { step, steps, name } => {
                self.steps = *steps;
                if self.stages.len() < *step {
                    self.stages.resize(*step, String::new());
                }
                self.stages[step - 1] = name.clone();
                self.push_log(format!("— {name} ({step}/{steps})"));
            }
            JobMessage::Log(line) => self.push_log(line.clone()),
            _ => {}
        }
    }
}

/// What a graph node's last job is doing (the Pipeline canvas shows it on the node).
#[derive(Debug, Clone, PartialEq)]
pub enum NodeRun {
    Running { line: String, fraction: Option<f32>, since: Instant },
    Done { took: Duration },
    Failed(String),
}

/// A run in progress shown in Explore: whether the view follows its head, and where the window
/// ended when the app last moved it (a different end: the user scrolled away).
#[derive(Clone)]
pub struct LiveFollow {
    pub follow: bool,
    last_end: f64,
    /// The device and source, for the title and the status.
    pub label: String,
    /// Sends a view's ops to the device as its chain (`None`: the source cannot take one).
    pub send: Option<LiveSend>,
    /// The source's controls (`None`: it takes none).
    pub control: Option<LiveControl>,
    /// Its state when last drawn (a change redraws even when no data comes).
    last_state: kitchen_ui::widgets::LiveState,
}

/// A live source's controls, for its live bar: its state, whether this client may control it, and
/// an action (blocking: run off the UI thread; what the source said, or why it refused).
#[derive(Clone)]
pub struct LiveControl {
    pub state: Arc<dyn Fn() -> kitchen_ui::widgets::LiveState + Send + Sync>,
    pub may_control: Arc<dyn Fn() -> bool + Send + Sync>,
    pub act: Arc<dyn Fn(kitchen_ui::widgets::LiveAction) -> Result<String, String> + Send + Sync>,
}

/// Sends ops (pipeline nodes in JSON) to a device as its chain: what it says, or why it refused.
/// Blocking: called off the UI thread.
pub type LiveSend = Arc<dyn Fn(Vec<String>) -> Result<String, String> + Send + Sync>;

/// The window a live view opens with (seconds).
pub const LIVE_WINDOW_SEC: f64 = 2.0;
/// How often a run in progress is asked how far it got.
const LIVE_POLL: std::time::Duration = std::time::Duration::from_millis(250);

/// Gives a longer snapshot of a run in progress when it has grown (`None`: no news); called off
/// the UI thread.
pub type LiveGrow = Arc<dyn Fn() -> Option<Dataset> + Send + Sync>;

/// A loaded recording.
pub struct Recording {
    pub sources: Arc<SourceSet>,
    pub name: String,
    /// Its file (`None`: in memory or synthetic).
    pub path: Option<PathBuf>,
    /// Spike events shown on traces and in the timeline overview (empty until an extraction runs).
    pub events: Arc<SpikeEventStore>,
}

impl Recording {
    pub fn new(sources: SourceSet, path: Option<PathBuf>) -> Self {
        let name = match &path {
            Some(p) => p.file_name().map_or_else(|| p.display().to_string(), |n| n.to_string_lossy().into_owned()),
            None => sources.default_entry().name.clone(),
        };
        Self { sources: Arc::new(sources), name, path, events: Arc::new(SpikeEventStore::default()) }
    }

    /// `32 ch · 30.0 kHz · 5 min 00 s` of the default source.
    pub fn summary(&self) -> String {
        self.summary_of(&self.sources.default_entry().id)
    }

    /// `32 ch · 30.0 kHz · 5 min 00 s` of source `id`.
    pub fn summary_of(&self, id: &str) -> String {
        let e = self.sources.entry(id);
        let hz = e.sample_rate.rate_hz();
        let rate = if hz >= 1000.0 { format!("{:.1} kHz", hz / 1000.0) } else { format!("{hz:.1} Hz") };
        format!("{} ch · {rate} · {}", e.channels, duration(e.duration_sec()))
    }
}

pub use dspk_pipeline::view::ViewPlan;

pub struct Store {
    /// The active recording (what Explore draws and Processing edits).
    pub recording: Option<Recording>,
    /// Other recordings loaded this session (each file once): switching to one is instant.
    pub loaded: Vec<Recording>,
    /// The open recording's videos (its project's, and those added): see `videos.rs`.
    videos: Vec<PathBuf>,
    /// A recording's source the Inspector shows (picked under Recordings; a view's focus clears it).
    pub inspected: Option<(PathBuf, String)>,
    pub timeline: TimelineState,
    /// The open recording is a device's run in progress: it grows, and the view follows its head
    /// unless the user moved away ([`Store::open_live`]).
    pub live: Option<LiveFollow>,
    live_task: Option<gpui_kit::Task<()>>,
    /// Channels shown, per source id, in display order.
    selection: HashMap<String, Vec<usize>>,
    pub workspace: Workspace,
    pub session: Session,
    session_path: Option<PathBuf>,
    /// What is being opened, while a file opens.
    pub opening: Option<String>,
    pub status: String,
    /// Recent status & system notifications (Lucem-style bottom-right bell popover).
    pub notifications: Vec<String>,
    pub unread_notifications: usize,
    pub notifications_open: bool,
    /// Render time and density of the latest frame (status bar).
    pub render_info: String,
    /// The playback clock while playing.
    clock: Option<Task<()>>,
    /// The app is drawn dark (the user's choice or the system's).
    dark: bool,
    /// Pyramid progress per source id being built: (samples built, of all).
    pub pyramids: HashMap<String, (u64, u64)>,
    /// When each source's overview was first seen building, and how far it was then (its rate:
    /// time left in the label).
    pyramid_clock: HashMap<String, (Instant, u64)>,
    /// The overview that finished last: its source, how long it took, and when (said for a few
    /// seconds: "Overview ready · built in 3 min 04 s").
    pyramid_ready: Option<(String, f64, Instant)>,
    /// The session document: views, their op chains, display and linked sortings. A project's is
    /// what its core holds, with the edits still on their way made on it (`project_session`).
    pub doc: Arc<SessionDoc>,
    doc_path: Option<PathBuf>,
    /// The sessions open in a project's core, and its runs.
    #[cfg(not(target_family = "wasm"))]
    projects: project_session::Projects,
    /// The recording whose unused chain caches were last cleared, and the chains kept then.
    #[cfg(not(target_family = "wasm"))]
    pruned: Option<(PathBuf, Vec<String>)>,
    /// The text last written to or read from `doc_path` (an edit from outside differs from it), of a
    /// session no core has.
    doc_text: String,
    /// Watches `doc_path` for edits made outside the app.
    _doc_watch: Option<Task<()>>,
    /// `settings.toml` and the text last written to or read from it.
    settings_path: Option<PathBuf>,
    settings_text: String,
    _settings_watch: Option<Task<()>>,
    /// Why what the user last opened in a page is not a recording here: shown on the start
    /// screen, under its buttons (not only in the status bar).
    pub open_note: Option<String>,
    /// The recordings of a folder picked in a page that holds several and no project file:
    /// "Which recording?" asks among them (a short list, not a file browser).
    pub open_choice: Vec<String>,
    /// Live preview of each view's op chain (views of the open recording with enabled ops).
    previews: HashMap<String, Arc<ProcessedSignal>>,
    /// The same, computed by the recording's server when this app cannot compute (a page
    /// without WebGPU): `remote::processed`.
    remote_previews: HashMap<String, Arc<dyn SignalBackend>>,
    /// The open recording's chains (dspk-pipeline's, as `dspk serve` and a page's engine keep
    /// them): views with the same chain share one, a branch reads the chain it starts with, and
    /// whitenings are fitted once per chain.
    chains: Arc<ProcessedChains>,
    /// Whitening fits running in the background, by key: the views built again when one is done.
    whiten_fitting: HashMap<String, Vec<String>>,
    /// The channel the Processing panel is about, and the op selected in it.
    pub picked_channel: Option<usize>,
    pub picked_op: Option<String>,
    pub job: Option<RunningJob>,
    /// What Explore offers for the open recording: convert it to NWB Zarr, or open its copy.
    pub convert_offer: Option<ConvertOffer>,
    /// The convert dialog is open (where to write the copy).
    pub convert_asking: bool,
    /// The compute device processing runs on (named once at start, off the UI thread).
    pub device: Option<crate::data::device::DeviceInfo>,
    /// The last job that failed: its label and why (cleared when the next job starts).
    pub last_failed: Option<(String, String)>,
    /// Graph nodes the running job works on, and every node's last run.
    job_nodes: Vec<String>,
    pub node_status: HashMap<String, NodeRun>,
    /// Floating windows, front last.
    pub floating: Vec<Floating>,
    /// Earlier documents (undo) and undone ones (redo), of a session no core has.
    history: Vec<Arc<SessionDoc>>,
    future: Vec<Arc<SessionDoc>>,
    /// The active view and channel subset last applied to the selection.
    applied_view: Option<(String, Option<Vec<usize>>)>,
    /// Event tables read so far, by path (read on first use; dropped when the set is set again).
    event_tables: HashMap<PathBuf, EventTable>,
}

impl EventEmitter<AppEvent> for Store {}

impl Store {
    pub fn new(session: Session, session_path: Option<PathBuf>) -> Self {
        crate::data::remote::set_profiles(&session.servers);
        // The RAM limit from the start (the setting, else the rule: a page without settings.toml
        // too, which otherwise kept dspk-core's 1 GiB)
        crate::data::settings::apply_memory(session.memory);
        Self {
            recording: None,
            loaded: Vec::new(),
            videos: Vec::new(),
            inspected: None,
            timeline: TimelineState::new(1.0),
            selection: HashMap::new(),
            workspace: session.workspace,
            session,
            session_path,
            opening: None,
            status: String::new(),
            notifications: Vec::new(),
            unread_notifications: 0,
            notifications_open: false,
            render_info: String::new(),
            clock: None,
            dark: true,
            pyramids: HashMap::new(),
            pyramid_clock: HashMap::new(),
            pyramid_ready: None,
            doc: Default::default(),
            doc_path: None,
            #[cfg(not(target_family = "wasm"))]
            projects: Default::default(),
            #[cfg(not(target_family = "wasm"))]
            pruned: None,
            doc_text: String::new(),
            _doc_watch: None,
            settings_path: None,
            settings_text: String::new(),
            _settings_watch: None,
            open_note: None,
            open_choice: Vec::new(),
            previews: HashMap::new(),
            remote_previews: HashMap::new(),
            live: None,
            live_task: None,
            chains: Arc::new(ProcessedChains::new("")),
            whiten_fitting: Default::default(),
            picked_channel: None,
            picked_op: None,
            job: None,
            convert_offer: None,
            convert_asking: false,
            device: None,
            last_failed: None,
            job_nodes: Vec::new(),
            node_status: HashMap::new(),
            floating: Vec::new(),
            history: Vec::new(),
            future: Vec::new(),
            applied_view: None,
            event_tables: HashMap::new(),
        }
    }
}

/// An event table as read, sorted by onset.
struct EventTable {
    events: Arc<Vec<crate::data::events::Event>>,
    /// Its longest event (s): how far before a window one that ends in it may begin.
    longest_s: f64,
}

impl EventTable {
    fn new(events: Vec<crate::data::events::Event>) -> Self {
        let longest_s = events.iter().filter_map(|e| Some(e.offset_s? - e.onset_s)).fold(0.0, f64::max);
        Self { events: Arc::new(events), longest_s }
    }
}

/// What differs between two documents, as the changes a command would have reported.
fn diff(before: &SessionDoc, after: &SessionDoc) -> Vec<Changed> {
    let mut out = diff_views(before, after);
    if before.graph != after.graph || before.recipes != after.recipes {
        out.push(Changed::Graph);
    }
    if before.epochs != after.epochs || before.placements != after.placements || before.event_sets != after.event_sets {
        out.push(Changed::Timeline);
    }
    if before.keep_original != after.keep_original || before.videos != after.videos {
        out.push(Changed::Files);
    }
    out
}

fn diff_views(before: &SessionDoc, after: &SessionDoc) -> Vec<Changed> {
    let ids = |d: &SessionDoc| {
        d.views.iter().map(|v| (v.id.clone(), v.name.clone(), v.recording.clone())).collect::<Vec<_>>()
    };
    if ids(before) != ids(after) || before.active_view != after.active_view {
        // Chains of the views kept may have changed too
        let mut out = vec![Changed::Views];
        for b in &after.views {
            if before.view(&b.id).is_some_and(|a| a.ops != b.ops) {
                out.push(Changed::Ops(b.id.clone()));
            }
        }
        return out;
    }
    let mut out = Vec::new();
    for (a, b) in before.views.iter().zip(&after.views) {
        if a.ops != b.ops {
            out.push(Changed::Ops(b.id.clone()));
        }
        if a.display != b.display {
            out.push(Changed::Display(b.id.clone()));
        }
        for id in a.plugins.keys().chain(b.plugins.keys()) {
            if a.plugins.get(id) != b.plugins.get(id) && !out.contains(&Changed::Plugin(b.id.clone(), id.clone())) {
                out.push(Changed::Plugin(b.id.clone(), id.clone()));
            }
        }
    }
    out
}

/// Seconds as `1 h 02 min`, `3 min 05 s`, `4.20 s` or `33 ms`.
pub fn duration(seconds: f64) -> String {
    let s = seconds.max(0.0);
    if s >= 3600.0 {
        format!("{} h {:02} min", (s / 3600.0) as u64, ((s % 3600.0) / 60.0) as u64)
    } else if s >= 60.0 {
        format!("{} min {:02} s", (s / 60.0) as u64, (s % 60.0) as u64)
    } else if s >= 1.0 {
        format!("{s:.2} s")
    } else {
        format!("{:.0} ms", s * 1e3)
    }
}

/// The file name of `path` for labels.
pub fn file_label(path: &Path) -> String {
    path.file_name().map_or_else(|| path.display().to_string(), |n| n.to_string_lossy().into_owned())
}

/// What a recording brings along, read off the UI thread when it opens ([`Store::load_extras`]).
struct RecordingExtras {
    /// Its saved epochs and those the file holds itself (NWB intervals), or why they were not read.
    epochs: Result<Vec<dspk_session::epoch::EpochDoc>, String>,
    /// The event tables of its derived store, sorted.
    tables: Vec<PathBuf>,
    /// Event tables read: those the session already listed and the derived store's.
    events: Vec<(PathBuf, Vec<crate::data::events::Event>)>,
}

impl RecordingExtras {
    /// Reads them (blocking: on a background thread). `start`: the recording's start, in seconds;
    /// `known`: the session's event tables not read yet; `home`: where its epochs are kept.
    fn read(path: &Path, start: f64, known: Vec<PathBuf>, home: crate::data::epochs::Home) -> Self {
        let mut epochs = crate::data::epochs::load(path, home).map_err(|e| e.to_string());
        if let Ok(found) = &mut epochs {
            found.extend(crate::plugin::plugins().iter().flat_map(|p| p.recording_epochs(path, start)));
        }
        let tables = crate::data::events::tables(path);
        let events = known
            .into_iter()
            .chain(tables.iter().cloned())
            .filter_map(|t| crate::data::events::read(&t).ok().map(|e| (t, e)))
            .collect();
        Self { epochs, tables, events }
    }
}

/// When `path` last changed (`None`: it is not there).
fn modified(path: &Path) -> Option<std::time::SystemTime> {
    std::fs::metadata(path).and_then(|m| m.modified()).ok()
}

/// Follows the file `path` ([`DOCUMENT_POLL`]): `changed` gets its new text each time it changes,
/// until the store goes. Its time and its text are read off the UI thread.
async fn watch_file(
    this: gpui_kit::WeakEntity<Store>,
    path: PathBuf,
    cx: &mut gpui_kit::AsyncApp,
    changed: impl Fn(&mut Store, String, &mut Context<Store>),
) {
    let mut seen = modified(&path);
    loop {
        cx.background_executor().timer(DOCUMENT_POLL).await;
        let now = cx.background_spawn({
            let path = path.clone();
            async move { modified(&path) }
        });
        let now = now.await;
        if now == seen {
            continue;
        }
        seen = now;
        let text = read_in_background(&path, cx).await.unwrap_or_default();
        if this.update(cx, |s, cx| changed(s, text, cx)).is_err() {
            break;
        }
    }
}

/// Reads `path` on a background thread.
async fn read_in_background(path: &Path, cx: &mut gpui_kit::AsyncApp) -> std::io::Result<String> {
    let path = path.to_path_buf();
    cx.background_spawn(async move { std::fs::read_to_string(&path) }).await
}
