//! [`LiveDevice`]: what runs on a device. Its sources (each with a raw tap); a chain checked for
//! live input, run on one source's blocks; a thread per source that acquires, keeps the recent data
//! in a ring, records it (unless a preview), and hands every tap's blocks to the clients subscribed.
//! A lost connection never stops it.

use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crate::live::{Caller, ControlOutcome, Device, Director, Lifecycle, LiveError, LiveResult, Subscription, wire};
use crate::protocol::{header_from_info, wire as session};
use dspk::io::ZarrOptions;
use dspk::io::live::{
    LiveBlock, LiveEvent, LiveLayout, LiveRing, LiveSource, LiveZarrWriter, RAW_BIN, RAW_ZARR, RawBinWriter,
    SessionLog, finalize_bin_to_zarr,
};
use dspk_ops::base::{ComputeTarget, DspError, DspResult, MemoryOrder, RecordingInfo, RecordingSource, SampleFormat};
use dspk_pipeline::live::{
    LiveChain, LiveRunner, LiveTapKind, Refusal, TapOutput, chain_of_ops, check_live, with_parameter,
};
use kitchen_network::auth::{Authority, Permission};
use kitchen_threads::lock;
use serde_json::json;
use tokio::sync::broadcast;

use crate::device::config::{DeviceConfig, SourceConfig, StorageMode, VideoReplayConfig};
use crate::device::revisions::{PipelineRevision, RevisionLog};
use crate::device::session_db::{TimelineBinRow, coalesce_bins};
use crate::device::sources::open_source;
use crate::device::taps::{TapData, TapHub, ViewProcessor};
use crate::device::video_source::{Mp4AnnexBSource, VideoStreamMeta};

mod chain_state;
mod recorder;
mod run_loop;
mod trait_impl;
mod video_loop;

/// Log entries a device keeps in memory.
const LOG_KEPT: usize = 2_000;
/// Device events queued per client.
const EVENT_QUEUE: usize = 1_024;
/// How long a run thread waits for a block before checking the stop flag and the source's health.
const SOURCE_WAIT: Duration = Duration::from_millis(100);
/// A source silent for this long is reported disconnected.
const SILENT: Duration = Duration::from_secs(1);
/// Status pushed to clients at least this often while running.
const STATUS_EVERY: Duration = Duration::from_secs(1);
/// A heartbeat line in the session log this often.
const HEARTBEAT_EVERY: Duration = Duration::from_secs(10);
/// Block latencies kept for the median.
const LATENCIES_KEPT: usize = 512;
/// The window a source's rate is measured over.
const RATE_WINDOW: Duration = Duration::from_secs(2);
/// A client's clock estimate is kept in the session log at most this often.
const CLOCK_LOG_EVERY: Duration = Duration::from_secs(1);
/// Seconds of a derived tap kept in its ring (range reads, views of the last seconds).
const DERIVED_RING_SECONDS: f64 = 30.0;
/// The session's settings in the data folder.
const SESSION_FILE: &str = "session-settings.json";
/// Before a past range is viewed through live ops, the chain runs on this much signal before it, so
/// its filters have settled (s).
const VIEW_WARMUP_SECONDS: f64 = 1.0;
/// Most values one range read or view reads.
const MAX_READ_VALUES: u64 = 8 << 20;

/// A source the device has, and what it delivers.
struct SourceSlot {
    config: SourceConfig,
    layout: LiveLayout,
}

/// A video replay source the device publishes on `TAP_KIND_VIDEO`.
struct VideoSlot {
    config: VideoReplayConfig,
    meta: VideoStreamMeta,
}

/// One source during a run.
struct SourceRun {
    layout: LiveLayout,
    ring: LiveRing,
    status: Mutex<wire::SourceStatus>,
    /// Its finalized Zarr store on disk (a recording), relative to the device's data folder.
    raw_path: Option<PathBuf>,
    /// Its active `raw.bin` on disk while recording (for concurrent lock-free `pread` read-back).
    raw_bin_path: Option<PathBuf>,
    /// Min / max columns from the run's start: zoomed-out views of any length, at once.
    overview: Mutex<dspk::io::live::overview::LiveOverview>,
}

/// What a run shares with the device while it runs (and after, for range reads).
struct RunShared {
    run: Mutex<wire::LiveRun>,
    sources: Vec<SourceRun>,
    health: Mutex<wire::DeviceHealth>,
    /// The session log of a recording.
    log: Mutex<Option<SessionLog>>,
    /// The recording's folder, absolute (`None`: a preview).
    folder: Option<PathBuf>,
    /// Signal taps of the chain: their last seconds.
    derived: Mutex<HashMap<String, Arc<LiveRing>>>,
    /// A chain with a parameter changed, for the run thread to take at its next block.
    pending_chain: Mutex<Option<LiveChain>>,
    /// The chain running now (`None`: raw taps only, or a video-only device).
    chain: Mutex<Option<LiveChain>>,
    /// Stores to finish after the run (raw.bin → raw.zarr), done once Stop has answered.
    finalize: Mutex<Vec<recorder::Finalize>>,
    /// The session's settings when the run started.
    session: wire::SessionSettings,
    /// Min / max columns of the chain's signal taps, by tap, for views zoomed out over the run.
    derived_overview: Mutex<HashMap<String, dspk::io::live::overview::LiveOverview>>,
}

struct Run {
    /// The GPU held for the live chain (`None` on the CPU runtime): no sort starts beside it in
    /// this process (`dspk_ops::base::lease`).
    _gpu: Option<dspk_ops::base::lease::Lease>,
    stop: Arc<AtomicBool>,
    /// Who asked it to stop (for the log).
    stopped_by: Arc<Mutex<String>>,
    threads: Vec<JoinHandle<()>>,
    shared: Arc<RunShared>,
}

struct Inner {
    lifecycle: Lifecycle,
    director: Director,
    chain: Option<LiveChain>,
    revisions: RevisionLog,
    run: Option<Run>,
    /// The last run's shared state (kept for range reads after a stop).
    last: Option<Arc<RunShared>>,
    /// Connections per client name.
    connected: HashMap<String, usize>,
    /// What the session keeps (history, storage, metadata), kept in the data folder.
    session: wire::SessionSettings,
}

pub struct LiveDevice {
    config: DeviceConfig,
    id: String,
    sources: Vec<SourceSlot>,
    videos: Vec<VideoSlot>,
    target: ComputeTarget,
    events: broadcast::Sender<wire::DeviceEvent>,
    taps: Arc<TapHub>,
    log: Arc<Mutex<VecDeque<wire::LogEntry>>>,
    /// In-memory 1-second timeline overview bins (mirrored to Turso `session.db` when recording).
    timeline_bins: Arc<Mutex<Vec<TimelineBinRow>>>,
    inner: Mutex<Inner>,
    /// Set when a run thread ends by itself (a source ended, the chain failed): the reason.
    ended: Arc<Mutex<Option<String>>>,
    /// The device's authority (who may connect): set when it serves, for pairing codes.
    authority: OnceLock<Arc<Authority>>,
    /// When each client's clock estimate was last logged.
    clock_logged: Mutex<HashMap<String, Instant>>,
    /// The newest view asked for per (client, plot): older ones still being made are dropped.
    views: Mutex<HashMap<(String, u64), u64>>,
    /// This device's own `Arc`, weakly.
    me: std::sync::Weak<LiveDevice>,
    /// Its session database (`<data>/session.db`): every session line, revision, mark and clock
    /// comparison, in Preview as in Recording (`None` when it could not be opened: logged).
    store: Option<crate::device::session_store::SessionStore>,
    /// What closed loops drive (`log` always).
    actuators: Mutex<crate::device::actuator::Actuators>,
}

fn header_of(layout: &LiveLayout) -> session::Header {
    let mut info = RecordingInfo::new(
        layout.name.clone(),
        layout.channel_count(),
        0,
        layout.sample_rate,
        layout.format,
        MemoryOrder::ChannelMajor,
    );
    info.channels = layout.channels.clone();
    header_from_info(&info)
}

/// Where a source's finalized Zarr store goes in a recording's folder: `raw.zarr` with one source,
/// else `raw-<source>.zarr`.
pub fn raw_store_name(sources: usize, name: &str) -> String {
    if sources == 1 {
        RAW_ZARR.to_string()
    } else {
        format!("raw-{}.zarr", crate::device::recordings::safe_label(name))
    }
}

/// Where a source's hot-path raw binary file goes while recording: `raw.bin` with one source,
/// else `raw-<source>.bin`.
pub fn raw_bin_name(sources: usize, name: &str) -> String {
    if sources == 1 { RAW_BIN.to_string() } else { format!("raw-{}.bin", crate::device::recordings::safe_label(name)) }
}

/// A viewer's ops on a live view: a chain of its own, run on the tap's values.
struct OpsView {
    runner: LiveRunner,
    /// The tap's channels it reads, in order.
    channels: Vec<usize>,
}

impl ViewProcessor for OpsView {
    fn process(
        &mut self,
        values: &[f32],
        channels: usize,
        samples: usize,
        first_sample: u64,
    ) -> Option<(u64, usize, usize, Vec<f32>)> {
        let mut stored = Vec::with_capacity(self.channels.len() * samples * 4);
        for &c in &self.channels {
            if c >= channels {
                return None;
            }
            for v in &values[c * samples..(c + 1) * samples] {
                stored.extend_from_slice(&v.to_le_bytes());
            }
        }
        let outputs = self.runner.process(&stored, samples, first_sample).ok()?;
        outputs.into_iter().find_map(|o| match o {
            TapOutput::Samples { first_sample, samples, channels, values, .. } => {
                Some((first_sample, samples, channels, values))
            }
            TapOutput::Events { .. } => None,
        })
    }
}

impl LiveDevice {
    /// Opens the device: its id, its sources' layouts (each opened once to learn it), the compute
    /// target, recordings a crash left open.
    pub fn open(config: DeviceConfig) -> DspResult<Arc<Self>> {
        config.check()?;
        std::fs::create_dir_all(&config.data)?;
        let id = device_id(&config.data)?;
        let mut sources = Vec::new();
        for source in &config.sources {
            let layout = match source.sensor_layout() {
                Some(layout) => layout?,
                None => open_source(source)?.layout().clone(),
            };
            sources.push(SourceSlot { config: source.clone(), layout });
        }
        let mut videos = Vec::new();
        for v in &config.videos {
            let meta = Mp4AnnexBSource::open(&v.name, &v.path, v.looped)
                .map_err(|e| DspError::InvalidConfig(format!("video {}: {e}", v.name)))?
                .meta()
                .clone();
            videos.push(VideoSlot { config: v.clone(), meta });
        }
        let target = match &config.runtime {
            Some(name) => ComputeTarget::parse(name).map_err(|e| DspError::InvalidConfig(e.to_string()))?,
            None => ComputeTarget::from_env().map_err(|e| DspError::InvalidConfig(e.to_string()))?,
        };
        let (events, _) = broadcast::channel(EVENT_QUEUE);
        let store = match crate::device::session_store::SessionStore::open(config.data.join("session.db"), &config.name)
        {
            Ok(s) => Some(s),
            Err(e) => {
                tracing::warn!("device {}: no session database: {e:#}", config.name);
                None
            }
        };
        let taps = Arc::new(TapHub::default());
        #[cfg(unix)]
        if config.local.shm {
            taps.share_locally(&config.name, config.local.slots);
        }
        let session = Self::load_session(&config);
        let device = Arc::new_cyclic(|me| Self {
            config,
            id,
            sources,
            videos,
            target,
            events,
            taps,
            log: Arc::default(),
            timeline_bins: Arc::default(),
            inner: Mutex::new(Inner {
                lifecycle: Lifecycle::default(),
                director: Director::default(),
                chain: None,
                revisions: RevisionLog::default(),
                run: None,
                last: None,
                connected: HashMap::new(),
                session,
            }),
            ended: Arc::default(),
            authority: OnceLock::new(),
            clock_logged: Mutex::default(),
            views: Mutex::default(),
            me: me.clone(),
            store,
            actuators: Mutex::default(),
        });
        for folder in crate::device::recordings::recover(&device.config.recordings_dir()) {
            device.log(
                wire::LogLevel::Warn,
                "recorder",
                format!("{} ended without a stop (a crash?): marked recovered", folder.display()),
            );
        }
        device.taps.set_taps(device.raw_taps());
        {
            let mut inner = lock(&device.inner);
            inner.lifecycle.ready();
            // Ready to run at once: its raw taps (and videos) until a chain is configured
            inner.lifecycle.end_configure(true, "ready: raw taps until a chain is configured");
        }
        for s in &device.sources {
            device.log(
                wire::LogLevel::Info,
                "device",
                format!(
                    "source {} ({}): {} channels at {} Hz, {}",
                    s.layout.name,
                    s.config.kind(),
                    s.layout.channel_count(),
                    s.layout.sample_rate.rate_hz(),
                    s.layout.format.name()
                ),
            );
        }
        device.log(wire::LogLevel::Info, "device", format!("ready; chains compute on {}", device.target.name()));
        Ok(device)
    }

    pub fn config(&self) -> &DeviceConfig {
        &self.config
    }

    /// Git-like revision history of pipeline deposits and live scalar parameter changes.
    pub fn revisions(&self) -> Vec<PipelineRevision> {
        lock(&self.inner).revisions.list()
    }

    /// The device's authority, so it can make pairing codes (set by [`crate::device::serve`]).
    pub fn set_authority(&self, authority: Arc<Authority>) {
        let _ = self.authority.set(authority);
    }

    fn source_index(&self, name: &str) -> Option<usize> {
        self.sources.iter().position(|s| s.layout.name == name)
    }

    fn raw_tap_of(layout: &LiveLayout) -> wire::TapInfo {
        let h = header_of(layout);
        wire::TapInfo {
            name: layout.name.clone(),
            endpoint: String::new(),
            kind: wire::TapKind::Samples as i32,
            direction: wire::TapDirection::Out as i32,
            node: String::new(),
            channels: h.channels,
            rate_hz: h.sample_rate_hz,
            format: h.format,
            waveform_samples: 0,
            tensor_shape: Vec::new(),
            codec: String::new(),
        }
    }

    fn video_tap_of(meta: &VideoStreamMeta) -> wire::TapInfo {
        let fps_num = (meta.fps * 1000.0).round().max(1.0) as u64;
        wire::TapInfo {
            name: meta.name.clone(),
            endpoint: String::new(),
            kind: wire::TapKind::Video as i32,
            direction: wire::TapDirection::Out as i32,
            node: String::new(),
            channels: Vec::new(),
            rate_hz: Some(session::Ratio { numerator: fps_num, denominator: 1000 }),
            format: session::SampleFormat::Unspecified as i32,
            waveform_samples: 0,
            tensor_shape: vec![meta.width, meta.height],
            codec: meta.codec.clone(),
        }
    }

    fn raw_taps(&self) -> Vec<wire::TapInfo> {
        self.sources
            .iter()
            .map(|s| Self::raw_tap_of(&s.layout))
            .chain(self.videos.iter().map(|v| Self::video_tap_of(&v.meta)))
            .collect()
    }

    /// The source a chain reads.
    fn chain_source(&self, chain: &LiveChain) -> usize {
        chain.source.as_deref().and_then(|n| self.source_index(n)).unwrap_or(0)
    }

    /// The taps of `chain`, besides the raw ones.
    fn chain_taps(&self, chain: &LiveChain) -> Vec<wire::TapInfo> {
        let raw = Self::raw_tap_of(&self.sources[self.chain_source(chain)].layout);
        // The chain's channels: those it reads, in its order (reorders after processing permute them)
        let mut channels: Vec<session::Channel> =
            chain.input_channels.iter().map(|&c| raw.channels[c].clone()).collect();
        for ch in &mut channels {
            (ch.gain, ch.offset) = (1.0, 0.0);
        }
        let mut by_node: HashMap<String, Vec<session::Channel>> = HashMap::new();
        for step in &chain.steps {
            if let Some(dspk_ops::Stage::ReorderChannels { order }) = &step.stage {
                channels = order.iter().map(|&i| channels[i].clone()).collect();
            }
            by_node.insert(step.node.clone(), channels.clone());
        }
        chain
            .taps
            .iter()
            .map(|t| {
                let events = t.kind == LiveTapKind::Events;
                wire::TapInfo {
                    name: t.name.clone(),
                    endpoint: String::new(),
                    kind: if events { wire::TapKind::Events } else { wire::TapKind::Samples } as i32,
                    direction: wire::TapDirection::Out as i32,
                    node: t.node.clone(),
                    channels: by_node.get(&t.node).cloned().unwrap_or_else(|| channels.clone()),
                    rate_hz: raw.rate_hz,
                    format: session::SampleFormat::F32 as i32,
                    waveform_samples: 0,
                    tensor_shape: Vec::new(),
                    codec: String::new(),
                }
            })
            .collect()
    }

    /// Checks a chain for this device: the live rule, and a source it has.
    fn check_chain(&self, text: &str) -> Result<LiveChain, Vec<Refusal>> {
        // The channel count is the source's: find the source first
        let named = dspk_pipeline::live::parse_live_spec(text).map(|(spec, _, settings)| {
            settings.source.or_else(|| {
                spec.nodes
                    .values()
                    .find_map(|n| if let dspk_pipeline::Node::Read { source, .. } = n { source.clone() } else { None })
            })
        });
        let index = match named {
            Ok(Some(n)) => self.source_index(&n).ok_or_else(|| {
                let have: Vec<&str> = self.sources.iter().map(|s| s.layout.name.as_str()).collect();
                vec![Refusal {
                    node: String::new(),
                    op: "read".into(),
                    reason: format!("source {n}: this device's sources are {}", have.join(", ")),
                }]
            })?,
            Ok(None) => 0,
            Err(e) => return Err(vec![Refusal { node: String::new(), op: String::new(), reason: e }]),
        };
        let chain = check_live(text, self.sources[index].layout.channel_count())?;
        if let Some(name) = &chain.actuate {
            let actuators = lock(&self.actuators);
            if !actuators.has(name) {
                return Err(vec![Refusal {
                    node: String::new(),
                    op: "actuate".into(),
                    reason: format!("actuator {name}: this device has {}", actuators.names().join(", ")),
                }]);
            }
        }
        Ok(chain)
    }

    /// Adds a log entry: kept in memory, sent to clients, and written to a recording's session log
    /// from `warn` up.
    pub fn log(&self, level: wire::LogLevel, source: &str, message: impl Into<String>) {
        let entry = wire::LogEntry {
            unix_ns: crate::live::unix_now_ns(),
            level: level as i32,
            source: source.into(),
            message: message.into(),
        };
        match level {
            wire::LogLevel::Error => tracing::error!("{source}: {}", entry.message),
            wire::LogLevel::Warn => tracing::warn!("{source}: {}", entry.message),
            _ => tracing::info!("{source}: {}", entry.message),
        }
        {
            let mut log = lock(&self.log);
            if log.len() == LOG_KEPT {
                log.pop_front();
            }
            log.push_back(entry.clone());
        }
        if level as i32 >= wire::LogLevel::Warn as i32 {
            self.session_log("log", json!({"level": level.as_str_name(), "source": source, "message": entry.message}));
        }
        let _ = self.events.send(wire::DeviceEvent { kind: Some(wire::device_event::Kind::Log(entry)) });
    }

    /// A line of the session: in the device's session database always (Preview or Recording),
    /// and in the running recording's session log while one is recording.
    fn session_log(&self, kind: &str, fields: serde_json::Value) {
        let shared = lock(&self.inner).run.as_ref().map(|r| r.shared.clone());
        if let Some(store) = &self.store {
            let sample = shared.as_ref().map_or(0, |s| lock(&s.run).head_sample);
            let level = fields.get("level").and_then(|l| l.as_str()).unwrap_or("info").to_ascii_lowercase();
            store.event(crate::live::unix_now_ns(), sample, &level, kind, &fields);
        }
        if let Some(shared) = shared
            && let Some(log) = lock(&shared.log).as_mut()
            && let Err(e) = log.log(kind, fields)
        {
            tracing::warn!("session log: {e}");
        }
    }

    /// A pipeline revision into the session database, with the spec it is.
    fn store_revision(&self, rev: &PipelineRevision, spec_json: &str) {
        if let Some(store) = &self.store {
            store.revision(rev, spec_json);
        }
    }

    /// The device's session database (tests, the log as a table).
    pub fn session_store(&self) -> Option<&crate::device::session_store::SessionStore> {
        self.store.as_ref()
    }

    /// Adds an actuator closed loops may drive (a hardware port; `log` is always there).
    pub fn add_actuator(&self, name: impl Into<String>, actuator: Box<dyn crate::device::actuator::Actuator>) {
        lock(&self.actuators).add(name, actuator);
    }

    fn push_status(&self) {
        let _ = self.events.send(wire::DeviceEvent { kind: Some(wire::device_event::Kind::Status(self.status())) });
    }

    /// After a run: its stores still to finish (raw.bin → raw.zarr) are done on a thread of their
    /// own, the device FINISHING meanwhile, so Stop answers at once.
    fn finish_files(&self, shared: Arc<RunShared>) {
        let jobs: Vec<recorder::Finalize> = std::mem::take(&mut *lock(&shared.finalize));
        if jobs.is_empty() {
            return;
        }
        lock(&self.inner).lifecycle.finishing();
        lock(&shared.health).finishing_progress = 0.0;
        self.push_status();
        let device = self.arc();
        let total = jobs.len();
        let spawned = std::thread::Builder::new().name("dspk-device-finish".into()).spawn(move || {
            let began = Instant::now();
            for (k, job) in jobs.into_iter().enumerate() {
                if let Err(e) = job.run(&shared.log) {
                    device.log(wire::LogLevel::Error, "recorder", format!("finishing the recording: {e}"));
                }
                lock(&shared.health).finishing_progress = (k + 1) as f32 / total as f32;
                device.push_status();
            }
            lock(&device.inner).lifecycle.finished();
            device.log(
                wire::LogLevel::Info,
                "recorder",
                format!("the recording's files are finished ({:.1} s)", began.elapsed().as_secs_f64()),
            );
            device.push_status();
        });
        if let Err(e) = spawned {
            self.log(wire::LogLevel::Error, "recorder", format!("could not finish the recording: {e}"));
            lock(&self.inner).lifecycle.finished();
        }
    }

    /// The session's settings as the device's configuration gives them.
    fn default_session(config: &DeviceConfig) -> wire::SessionSettings {
        wire::SessionSettings {
            history_seconds: config.ring.seconds,
            codec: match config.recording.compression {
                crate::device::config::Compression::Zstd => "zstd".into(),
                crate::device::config::Compression::None => "none".into(),
            },
            delete_bin: config.recording.delete_bin_after_zarr,
            metadata_json: String::new(),
        }
    }

    /// The session's settings kept in the data folder, else the configuration's.
    fn load_session(config: &DeviceConfig) -> wire::SessionSettings {
        let path = config.data.join(SESSION_FILE);
        std::fs::read_to_string(&path)
            .ok()
            .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok())
            .map(|v| wire::SessionSettings {
                history_seconds: v["history_seconds"].as_f64().unwrap_or(config.ring.seconds),
                codec: v["codec"].as_str().unwrap_or("zstd").to_string(),
                delete_bin: v["delete_bin"].as_bool().unwrap_or(config.recording.delete_bin_after_zarr),
                metadata_json: v["metadata_json"].as_str().unwrap_or("").to_string(),
            })
            .unwrap_or_else(|| Self::default_session(config))
    }

    /// Keeps `session` in the data folder.
    fn save_session(&self, session: &wire::SessionSettings) -> std::io::Result<()> {
        let v = json!({
            "history_seconds": session.history_seconds,
            "codec": session.codec,
            "delete_bin": session.delete_bin,
            "metadata_json": session.metadata_json,
        });
        std::fs::write(self.config.data.join(SESSION_FILE), serde_json::to_vec_pretty(&v).unwrap_or_default())
    }

    /// Ends a run whose thread ended by itself (a source ended, the chain failed). The run's
    /// threads are waited for without the device's lock: they take it to report their status.
    fn reap(&self) {
        let Some(reason) = lock(&self.ended).take() else { return };
        let run = {
            let mut inner = lock(&self.inner);
            let run = inner.run.take();
            if let Some(run) = &run {
                inner.last = Some(run.shared.clone());
            }
            run
        };
        let ended = run.map(|run| {
            run.stop.store(true, Ordering::Relaxed);
            for t in run.threads {
                let _ = t.join();
            }
            // Not when a client stopped it meanwhile and started another
            let mut inner = lock(&self.inner);
            if inner.run.is_none() {
                let _ = inner.lifecycle.stop(reason.clone());
            }
            run.shared
        });
        self.log(wire::LogLevel::Warn, "device", format!("the run ended: {reason}"));
        if let Some(shared) = ended {
            self.finish_files(shared);
        }
        self.push_status();
    }

    fn require_director(inner: &mut Inner, caller: &Caller) -> LiveResult<()> {
        let now = Instant::now();
        if inner.director.is_director(&caller.name, now) {
            return Ok(());
        }
        Err(LiveError::not_director(inner.director.holder(now).unwrap_or("")))
    }

    /// Zarr options for data at `rate_hz` stored with `codec` (the session's: "zstd", "none").
    fn zarr_options(&self, rate_hz: f64, codec: &str) -> ZarrOptions {
        let chunk = ((self.config.recording.chunk_seconds * rate_hz).round() as usize).max(1);
        let compression = match codec {
            "none" => dspk::io::ZarrCompression::None,
            _ => self.config.recording.zarr_compression(),
        };
        ZarrOptions { chunk_samples: chunk, compression, ..Default::default() }
    }

    fn runner_for(&self, chain: &LiveChain) -> DspResult<LiveRunner> {
        let layout = &self.sources[self.chain_source(chain)].layout;
        let mut runner = LiveRunner::new(
            chain.clone(),
            self.target,
            layout.sample_rate.rate_hz(),
            layout.format,
            layout.channels.iter().map(|c| c.gain).collect(),
            layout.channels.iter().map(|c| c.offset).collect(),
        )?;
        // Kernels compiled and buffers made now, not on the first real block; the buffers kept
        // apart from the pools (persistent), so nothing releases them during the session
        runner.warm_persistent()?;
        Ok(runner)
    }

    fn current_shared(&self) -> Option<Arc<RunShared>> {
        let inner = lock(&self.inner);
        inner.run.as_ref().map(|r| r.shared.clone()).or_else(|| inner.last.clone())
    }

    /// Values of `tap` over `range`, scaled: a source's raw data from its ring or its recording, a
    /// signal tap of the chain from its ring or its recorded store.
    fn read_tap(&self, tap: &str, channels: &[usize], range: std::ops::Range<u64>) -> LiveResult<Vec<f32>> {
        let shared = self.current_shared().ok_or_else(|| LiveError::wrong_state("no run yet"))?;
        let run = lock(&shared.run).clone();
        let n = (range.end - range.start) as usize;
        let from_disk = |rel: &std::path::Path| -> LiveResult<Vec<f32>> {
            let rec = dspk::io::ZarrRecording::open(&self.config.data.join(rel))
                .map_err(|e| LiveError::internal(e.to_string()))?;
            let mut out = vec![0.0f32; channels.len() * n];
            rec.read(channels, range.clone(), &mut out).map_err(|e| LiveError::invalid(e.to_string()))?;
            Ok(out)
        };
        if let Some(i) = self.source_index(tap) {
            let src = &shared.sources[i];
            check_channels(channels, src.layout.channel_count())?;
            if let Some(values) = src.ring.read(channels, range.clone()) {
                return Ok(values);
            }
            // Mid-run historical read-back: prefer active `raw.bin` via lock-free pread if present
            if let Some(bin_rel) = &src.raw_bin_path {
                let abs = self.config.data.join(bin_rel);
                if abs.exists() {
                    return RawBinWriter::read_range(&abs, &src.layout, channels, range)
                        .map_err(|e| LiveError::invalid(e.to_string()));
                }
            }
            let raw = src.raw_path.clone().ok_or_else(|| {
                LiveError::invalid("a preview keeps only its last seconds (the ring): this range is gone")
            })?;
            return from_disk(&raw);
        }
        let ring = lock(&shared.derived)
            .get(tap)
            .cloned()
            .ok_or_else(|| LiveError::not_found(format!("no signal tap {tap} in this run")))?;
        check_channels(channels, ring.layout().channel_count())?;
        if let Some(values) = ring.read(channels, range.clone()) {
            return Ok(values);
        }
        let recorded = lock(&shared.chain).as_ref().is_some_and(|c| c.taps.iter().any(|t| t.name == tap && t.record));
        if !(run.recording && recorded) {
            return Err(LiveError::invalid(format!(
                "tap {tap} keeps only its last seconds (it is not recorded): this range is gone"
            )));
        }
        from_disk(&PathBuf::from(&run.path).join(format!("{}.zarr", crate::device::recordings::safe_label(tap))))
    }

    /// Stops a run because the device is shutting down (a signal): the recording ends cleanly.
    pub fn shutdown(&self, why: &str) {
        let run = {
            let mut inner = lock(&self.inner);
            let _ = inner.lifecycle.stop(format!("the device stopped: {why}"));
            inner.run.take()
        };
        if let Some(run) = run {
            *lock(&run.stopped_by) = format!("the device ({why})");
            run.stop.store(true, Ordering::Relaxed);
            for t in run.threads {
                let _ = t.join();
            }
            // The process is ending: the files are finished before it does
            let jobs: Vec<recorder::Finalize> = std::mem::take(&mut *lock(&run.shared.finalize));
            for job in jobs {
                if let Err(e) = job.run(&run.shared.log) {
                    self.log(wire::LogLevel::Error, "recorder", format!("finishing the recording: {e}"));
                }
            }
            lock(&self.inner).last = Some(run.shared);
            self.log(wire::LogLevel::Info, "device", format!("the run was stopped: {why}"));
        }
    }

    fn chain_info(&self, chain: &LiveChain) -> wire::ChainInfo {
        let layout = &self.sources[self.chain_source(chain)].layout;
        wire::ChainInfo {
            spec_json: chain.spec_json.clone(),
            block_samples: ((chain.block_ms / 1000.0 * layout.sample_rate.rate_hz()).round() as u32).max(1),
            delay_samples: chain.delay_samples,
            taps: self.raw_taps().into_iter().chain(self.chain_taps(chain)).collect(),
        }
    }

    /// A runner for a viewer's ops over `channels` channels of a tap at `rate`.
    fn ops_runner(&self, ops: &[String], channels: usize, rate: f64) -> LiveResult<LiveRunner> {
        let block_ms = lock(&self.inner).chain.as_ref().map_or(dspk_pipeline::live::DEFAULT_BLOCK_MS, |c| c.block_ms);
        let chain = chain_of_ops(ops, channels, block_ms)
            .map_err(|r| LiveError::invalid(r.iter().map(|r| r.reason.clone()).collect::<Vec<_>>().join("; ")))?;
        LiveRunner::new(chain, self.target, rate, SampleFormat::F32, vec![1.0; channels], vec![0.0; channels])
            .map_err(|e| LiveError::invalid(e.to_string()))
    }

    /// This device as an `Arc`, for the run threads (the [`Device`] trait takes `&self`; a device
    /// is only made by [`Self::open`], inside an `Arc`).
    fn arc(&self) -> Arc<Self> {
        self.me.upgrade().expect("a LiveDevice lives in the Arc LiveDevice::open made")
    }
}

fn check_channels(channels: &[usize], total: usize) -> LiveResult<()> {
    match channels.iter().find(|&&c| c >= total) {
        Some(bad) => Err(LiveError::invalid(format!("channel {bad} does not exist ({total} channels)"))),
        None => Ok(()),
    }
}

fn rate_of(info: &wire::TapInfo) -> f64 {
    info.rate_hz.as_ref().map_or(0.0, |r| r.numerator as f64 / r.denominator.max(1) as f64)
}

/// The device's id: made once, kept in its data folder.
fn device_id(data: &std::path::Path) -> DspResult<String> {
    let path = data.join("device-id");
    if let Ok(id) = std::fs::read_to_string(&path) {
        let id = id.trim().to_string();
        if !id.is_empty() {
            return Ok(id);
        }
    }
    use std::hash::{BuildHasher, Hasher};
    let mut h = std::collections::hash_map::RandomState::new().build_hasher();
    h.write_u128(std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0));
    h.write_u32(std::process::id());
    let id = format!("{:016x}", h.finish());
    std::fs::write(&path, &id)?;
    Ok(id)
}

/// Min / max columns of channel-major `values` (`rows × n`) in `width` columns.
fn columns(values: &[f32], rows: usize, n: usize, width: usize) -> session::Columns {
    let width = width.min(n).max(1);
    let mut min_max = vec![0.0f32; 2 * rows * width];
    for r in 0..rows {
        let row = &values[r * n..(r + 1) * n];
        for col in 0..width {
            let (a, b) = (col * n / width, ((col + 1) * n / width).max(col * n / width + 1).min(n));
            let at = 2 * (r * width + col);
            min_max[at] = row[a..b].iter().copied().fold(f32::INFINITY, f32::min);
            min_max[at + 1] = row[a..b].iter().copied().fold(f32::NEG_INFINITY, f32::max);
        }
    }
    session::Columns { min_max, complete: true }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dspk::io::live::GeneratorParams;

    /// A run's threads take the device's lock (its status) until they end: reaping must not hold
    /// it while it waits for them.
    #[test]
    fn a_run_that_ended_by_itself_is_reaped_while_its_threads_report_status() {
        let data = std::env::temp_dir().join(format!("dspk-reap-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&data);
        let params = GeneratorParams { channels: 2, sample_rate_hz: 1000.0, ..Default::default() };
        let config = DeviceConfig::generator(data.clone(), "127.0.0.1:0".parse().unwrap(), params);
        let device = LiveDevice::open(config).unwrap();
        let director = Caller { name: "test".into(), may_control: true };
        device.connected(&director);
        device.request_control(&director).unwrap();
        device.start(&director, wire::Start::default()).unwrap();
        // A thread of the run that wants the device's status after it was told to stop
        {
            let mut inner = lock(&device.inner);
            let run = inner.run.as_mut().expect("a run");
            let (stop, reporting) = (run.stop.clone(), device.clone());
            run.threads.push(std::thread::spawn(move || {
                while !stop.load(Ordering::Relaxed) {
                    std::thread::sleep(Duration::from_millis(1));
                }
                std::thread::sleep(Duration::from_millis(50));
                reporting.push_status();
            }));
        }
        *lock(&device.ended) = Some("the source ended".into());
        let (done, reaped) = std::sync::mpsc::channel();
        let reaping = device.clone();
        std::thread::spawn(move || {
            reaping.reap();
            let _ = done.send(());
        });
        reaped.recv_timeout(Duration::from_secs(20)).expect("the run's threads end while it is reaped");
        let status = device.status();
        assert_eq!(status.state, wire::DeviceState::Stopped as i32);
        assert!(status.run.is_some(), "the ended run is kept for reads");
        drop(device);
        let _ = std::fs::remove_dir_all(&data);
    }
}
