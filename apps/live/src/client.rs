//! Asynchronous QUIC bridge between the GPUI `dspk-live` interface and a running `dspk-device`
//! Source Engine. All network I/O runs on a dedicated Tokio thread so the UI thread never blocks.

use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use dspk::io::live::UiRollingRing;
use dspk_stream::live::quic::{DeviceClient, live_client_config};
use dspk_stream::live::wire;
use kitchen_network::auth::ClientIdentity;
use kitchen_network::tls::ServerTrust;
use tokio::sync::mpsc;

use crate::state::LiveLifecycle;
use crate::video_bridge::{EncodedVideoPacket, LiveVideoDecoder, LiveVideoRing};

/// Commands sent from the GPUI thread to the background QUIC worker.
#[derive(Debug, Clone)]
pub enum LiveCommand {
    Connect { addr: String, name: String, identity: PathBuf },
    ConnectVideo { addr: String, name: String, identity: PathBuf },
    ToggleLiveSubscribe { active: bool },
    StartPreview { label: String },
    StartRecording { label: String },
    Stop,
    Mark { label: String },
    SetScalar { node: String, param: String, value_json: String },
    DepositDefaultChain,
}

/// Snapshot of the connected Source Engine's health, state, and catch-up status.
#[derive(Debug, Clone)]
pub struct LiveTelemetry {
    pub connected: bool,
    pub device_name: String,
    pub endpoint: String,
    pub director: String,
    pub lifecycle: LiveLifecycle,
    pub head_sample: u64,
    pub sample_rate_hz: f64,
    pub channels: usize,
    pub lost_samples: u64,
    pub frames_dropped: u64,
    pub latency_med_us: u32,
    pub latency_max_us: u32,
    pub recording_path: String,
    pub catchup_notice: Option<String>,
    pub last_error: Option<String>,
    pub revision_log: Vec<String>,
    pub timeline_bins: Vec<wire::TimelineBin>,
    pub video_connected: bool,
    pub video_frames_rx: u64,
    pub live_subscribed: bool,
}

impl Default for LiveTelemetry {
    fn default() -> Self {
        Self {
            connected: false,
            device_name: "rig-01 (disconnected)".into(),
            endpoint: "127.0.0.1:50060".into(),
            director: "none".into(),
            lifecycle: LiveLifecycle::Idle,
            head_sample: 0,
            sample_rate_hz: 30_000.0,
            channels: 32,
            lost_samples: 0,
            frames_dropped: 0,
            latency_med_us: 0,
            latency_max_us: 0,
            recording_path: String::new(),
            catchup_notice: None,
            last_error: None,
            revision_log: vec![
                "rev #1 · initial causal chain (HP 300 Hz -> CAR -> Crossings)".into(),
            ],
            timeline_bins: Vec::new(),
            video_connected: false,
            video_frames_rx: 0,
            live_subscribed: false,
        }
    }
}

/// Handle held by the GPUI root view to send commands and read the latest [`LiveTelemetry`] and
/// bounded [`UiRollingRing`].
#[derive(Clone)]
pub struct LiveBridge {
    tx: mpsc::UnboundedSender<LiveCommand>,
    telemetry: Arc<Mutex<LiveTelemetry>>,
    ring: Arc<Mutex<UiRollingRing>>,
    video: LiveVideoDecoder,
}

impl LiveBridge {
    /// Spawns the background Tokio worker thread and returns the non-blocking handle.
    pub fn spawn() -> Self {
        let (tx, rx) = mpsc::unbounded_channel();
        let telemetry = Arc::new(Mutex::new(LiveTelemetry::default()));
        let ring = Arc::new(Mutex::new(UiRollingRing::new(32, 30_000 * 60)));
        let video = LiveVideoDecoder::spawn(400, 450, 300);
        let t = telemetry.clone();
        let r = ring.clone();
        let v = video.clone();
        std::thread::Builder::new()
            .name("dspk-live-net".into())
            .spawn(move || {
                let rt = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .expect("dspk-live tokio runtime");
                rt.block_on(worker_loop(rx, t, r, v));
            })
            .expect("spawn dspk-live-net");
        Self { tx, telemetry, ring, video }
    }

    pub fn send(&self, cmd: LiveCommand) {
        let _ = self.tx.send(cmd);
    }

    pub fn snapshot(&self) -> LiveTelemetry {
        self.telemetry.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    pub fn ring(&self) -> Arc<Mutex<UiRollingRing>> {
        self.ring.clone()
    }

    pub fn video_ring(&self) -> Arc<Mutex<LiveVideoRing>> {
        self.video.ring()
    }
}

const DEFAULT_CAUSAL_CHAIN: &str = r#"{"dspk_pipeline": 1, "live": {"block_ms": 10},
  "nodes": {
    "in": {"op": "read"},
    "hp": {"op": "iir", "band": "highpass", "cutoff": [300], "mode": "forward", "tap": "filtered"},
    "spikes": {"op": "crossings", "level": -60, "direction": "falling", "refractory_ms": 1, "tap": "spikes"}
  },
  "edges": [["in", "hp"], ["hp", "spikes"]]}"#;

async fn worker_loop(
    mut rx: mpsc::UnboundedReceiver<LiveCommand>,
    shared: Arc<Mutex<LiveTelemetry>>,
    ring: Arc<Mutex<UiRollingRing>>,
    video_decoder: LiveVideoDecoder,
) {
    let mut client: Option<Arc<DeviceClient>> = None;
    let mut video_client: Option<Arc<DeviceClient>> = None;
    let mut ephys_task: Option<tokio::task::JoinHandle<()>> = None;
    let mut video_task: Option<tokio::task::JoinHandle<()>> = None;
    let mut tick = tokio::time::interval(Duration::from_millis(500));

    loop {
        tokio::select! {
            Some(cmd) = rx.recv() => {
                match cmd {
                    LiveCommand::Connect { addr, name, identity } => {
                        match connect_device(&addr, &name, &identity).await {
                            Ok(c) => {
                                let info = c.welcome().device.clone();
                                let mut t = shared.lock().unwrap_or_else(|e| e.into_inner());
                                t.connected = true;
                                t.endpoint = addr;
                                t.last_error = None;
                                if let Some(d) = info {
                                    t.device_name = d.name;
                                    if let Some(src) = d.sources.first() {
                                        t.channels = src.channels.len().max(1);
                                        if let Some(r) = &src.sample_rate_hz {
                                            t.sample_rate_hz = r.numerator as f64 / r.denominator.max(1) as f64;
                                        }
                                    }
                                    if let Some(st) = d.status {
                                        apply_status(&mut t, &st);
                                        t.catchup_notice = Some(format!(
                                            "Connected to {}: state={}, head_sample={}, lost={}",
                                            t.device_name, t.lifecycle.label(), t.head_sample, t.lost_samples
                                        ));
                                    }
                                }
                                client = Some(Arc::new(c));
                            }
                            Err(e) => {
                                let mut t = shared.lock().unwrap_or_else(|e| e.into_inner());
                                t.connected = false;
                                t.last_error = Some(e.to_string());
                            }
                        }
                    }
                    LiveCommand::DepositDefaultChain => {
                        if let Some(c) = &client {
                            let _ = c.request_control().await;
                            match c.configure(DEFAULT_CAUSAL_CHAIN, false).await {
                                Ok(res) if res.refusals.is_empty() => {
                                    let mut t = shared.lock().unwrap_or_else(|e| e.into_inner());
                                    let n = t.revision_log.len() + 1;
                                    t.revision_log.push(format!("rev #{n} · deposited causal chain (HP 300 Hz -> Crossings)"));
                                    t.last_error = None;
                                }
                                Ok(res) => {
                                    let msg = res.refusals.into_iter().map(|r| r.reason).collect::<Vec<_>>().join("; ");
                                    shared.lock().unwrap_or_else(|e| e.into_inner()).last_error = Some(msg);
                                }
                                Err(e) => shared.lock().unwrap_or_else(|e| e.into_inner()).last_error = Some(e.to_string()),
                            }
                        }
                    }
                    LiveCommand::StartPreview { label } => {
                        if let Some(c) = &client {
                            let _ = c.request_control().await;
                            match c.start(false, &label, "").await {
                                Ok(st) => apply_status(&mut shared.lock().unwrap_or_else(|e| e.into_inner()), &st),
                                Err(e) => shared.lock().unwrap_or_else(|e| e.into_inner()).last_error = Some(e.to_string()),
                            }
                        }
                    }
                    LiveCommand::StartRecording { label } => {
                        if let Some(c) = &client {
                            let _ = c.request_control().await;
                            match c.start(true, &label, "").await {
                                Ok(st) => apply_status(&mut shared.lock().unwrap_or_else(|e| e.into_inner()), &st),
                                Err(e) => shared.lock().unwrap_or_else(|e| e.into_inner()).last_error = Some(e.to_string()),
                            }
                        }
                    }
                    LiveCommand::Stop => {
                        if let Some(c) = &client {
                            let _ = c.request_control().await;
                            match c.stop().await {
                                Ok(st) => apply_status(&mut shared.lock().unwrap_or_else(|e| e.into_inner()), &st),
                                Err(e) => shared.lock().unwrap_or_else(|e| e.into_inner()).last_error = Some(e.to_string()),
                            }
                        }
                    }
                    LiveCommand::ConnectVideo { addr, name, identity } => {
                        match connect_device(&addr, &name, &identity).await {
                            Ok(vc) => {
                                video_client = Some(Arc::new(vc));
                                shared.lock().unwrap_or_else(|e| e.into_inner()).video_connected = true;
                            }
                            Err(e) => {
                                shared.lock().unwrap_or_else(|e| e.into_inner()).last_error =
                                    Some(format!("video connect {addr}: {e}"));
                            }
                        }
                    }
                    LiveCommand::ToggleLiveSubscribe { active } => {
                        shared.lock().unwrap_or_else(|e| e.into_inner()).live_subscribed = active;
                        if let Some(h) = ephys_task.take() {
                            h.abort();
                        }
                        if let Some(h) = video_task.take() {
                            h.abort();
                        }
                        if active && let Some(ec) = client.clone() {
                            let ring_bg = ring.clone();
                            let sh = shared.clone();
                            ephys_task = Some(tokio::spawn(async move {
                                let taps = ec.list_taps().await.unwrap_or_default();
                                let Some(stap) = taps.into_iter().find(|t| t.kind == wire::TapKind::Samples as i32) else {
                                    return;
                                };
                                let ch_total = stap.channels.len().max(1);
                                let ch_pick: Vec<u32> = (0..ch_total.min(32) as u32).collect();
                                let n_ch = ch_pick.len();
                                let gains: Vec<f32> =
                                    ch_pick.iter().map(|&c| stap.channels.get(c as usize).map_or(1.0, |ch| ch.gain)).collect();
                                let is_f32 = stap.format == dspk_stream::protocol::wire::SampleFormat::F32 as i32;
                                if let Ok(mut srx) = ec.subscribe(&stap.name, &ch_pick).await {
                                    while let Ok(Some(frame)) = srx.next().await {
                                        let samples = frame.count as usize;
                                        if samples == 0 || frame.data.is_empty() {
                                            continue;
                                        }
                                        let mut vals = vec![0.0f32; n_ch * samples];
                                        if is_f32 {
                                            for (dst, chunk) in vals.iter_mut().zip(frame.data.chunks_exact(4)) {
                                                *dst = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                                            }
                                        } else {
                                            for ch in 0..n_ch {
                                                let g = gains[ch];
                                                let row_off = ch * samples * 2;
                                                for s in 0..samples {
                                                    let idx = row_off + s * 2;
                                                    if idx + 1 < frame.data.len() {
                                                        let raw = i16::from_le_bytes([frame.data[idx], frame.data[idx + 1]]);
                                                        vals[ch * samples + s] = f32::from(raw) * g;
                                                    }
                                                }
                                            }
                                        }
                                        ring_bg
                                            .lock()
                                            .unwrap_or_else(|e| e.into_inner())
                                            .push_f32(frame.first_sample, samples, &vals);
                                        sh.lock().unwrap_or_else(|e| e.into_inner()).head_sample =
                                            frame.first_sample + samples as u64;
                                    }
                                }
                            }));
                        }
                        if active && let Some(vc) = video_client.clone() {
                            let dec = video_decoder.clone();
                            let sh = shared.clone();
                            video_task = Some(tokio::spawn(async move {
                                let taps = vc.list_taps().await.unwrap_or_default();
                                let Some(vtap) = taps.into_iter().find(|t| t.kind == wire::TapKind::Video as i32) else {
                                    return;
                                };
                                let codec = vtap.codec.clone();
                                if let Ok(mut vrx) = vc.subscribe(&vtap.name, &[]).await {
                                    while let Ok(Some(frame)) = vrx.next().await {
                                        dec.try_push(EncodedVideoPacket {
                                            index: frame.first_sample as usize,
                                            pts_ns: frame.source_time_ns,
                                            codec: codec.clone(),
                                            bytes: frame.data,
                                        });
                                        sh.lock().unwrap_or_else(|e| e.into_inner()).video_frames_rx += 1;
                                    }
                                }
                            }));
                        }
                    }
                    LiveCommand::Mark { label } => {
                        if let Some(c) = &client {
                            let _ = c.mark(0, &label).await;
                        }
                    }
                    LiveCommand::SetScalar { node, param, value_json } => {
                        if let Some(c) = &client {
                            let _ = c.request_control().await;
                            match c.set_parameter(&node, &param, &value_json).await {
                                Ok(st) => {
                                    let mut t = shared.lock().unwrap_or_else(|e| e.into_inner());
                                    apply_status(&mut t, &st);
                                    let n = t.revision_log.len() + 1;
                                    let head = t.head_sample;
                                    t.revision_log.push(format!("rev #{n} · {node}.{param} = {value_json} @ sample {head}"));
                                }
                                Err(e) => shared.lock().unwrap_or_else(|e| e.into_inner()).last_error = Some(e.to_string()),
                            }
                        }
                    }
                }
            }
            _ = tick.tick() => {
                if let Some(c) = &client {
                    match c.status().await {
                        Ok(st) => {
                            let summary = c.timeline_summary("", 200).await.ok();
                            let mut guard = shared.lock().unwrap_or_else(|e| e.into_inner());
                            apply_status(&mut guard, &st);
                            if let Some(s) = summary {
                                guard.timeline_bins = s.bins;
                            }
                        }
                        Err(e) => {
                            let mut t = shared.lock().unwrap_or_else(|e| e.into_inner());
                            t.connected = false;
                            t.last_error = Some(format!("connection lost: {e}"));
                            client = None;
                        }
                    }
                }
            }
        }
    }
}

async fn connect_device(addr: &str, name: &str, identity: &PathBuf) -> anyhow::Result<DeviceClient> {
    let id = ClientIdentity::from_file(identity)?;
    let cfg = live_client_config(&ServerTrust::from_identity(&id), Some(&id))?;
    let sock = tokio::net::lookup_host(addr).await?.next().ok_or_else(|| anyhow::anyhow!("no address for {addr}"))?;
    Ok(DeviceClient::connect(sock, name, cfg).await?)
}

fn apply_status(t: &mut LiveTelemetry, st: &wire::DeviceStatus) {
    t.director = if st.director.is_empty() { "none".into() } else { st.director.clone() };
    if let Some(run) = &st.run {
        t.head_sample = run.head_sample;
        t.lost_samples = run.lost_samples;
        t.recording_path = run.path.clone();
        t.lifecycle = if !run.running {
            LiveLifecycle::Idle
        } else if run.recording {
            LiveLifecycle::Recording
        } else {
            LiveLifecycle::Preview
        };
    } else {
        t.lifecycle = LiveLifecycle::Idle;
    }
    if let Some(h) = &st.health {
        t.frames_dropped = h.frames_dropped;
        t.latency_med_us = h.block_latency_median_us;
        t.latency_max_us = h.block_latency_max_us;
    }
}
