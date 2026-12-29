//! A run: started from the device's sources and chain ([`LiveDevice::start_run`]), then a thread
//! per source ([`SourceLoop`]) that acquires, records, publishes, and runs the chain.

use super::chain_state::ChainState;
use super::recorder::RawRecorder;
use super::*;
use crate::device::events_file::EventsWriter;

impl LiveDevice {
    pub(super) fn start_run(self: &Arc<Self>, caller: &Caller, request: &wire::Start) -> LiveResult<()> {
        let mut inner = lock(&self.inner);
        Self::require_director(&mut inner, caller)?;
        let chain = inner.chain.clone();
        let session = inner.session.clone();
        inner.lifecycle.start()?;
        let fail = |inner: &mut Inner, e: String| {
            let _ = inner.lifecycle.stop(format!("could not start: {e}"));
            LiveError::internal(e)
        };
        let mut sources = Vec::new();
        for slot in &self.sources {
            match open_source(&slot.config) {
                Ok(s) => sources.push(s),
                Err(e) => return Err(fail(&mut inner, format!("source {}: {e}", slot.layout.name))),
            }
        }
        let mut video_sources = Vec::new();
        for slot in &self.videos {
            match Mp4AnnexBSource::open(&slot.config.name, &slot.config.path, slot.config.looped) {
                Ok(v) => video_sources.push(v),
                Err(e) => return Err(fail(&mut inner, format!("video {}: {e}", slot.config.name))),
            }
        }
        let chain_source = chain.as_ref().map(|c| self.chain_source(c)).unwrap_or(0);
        // The GPU for the live chain while it runs (a GPU runtime): refused while a batch job
        // (a sort) holds it in this process
        let gpu = if chain.is_none() {
            None
        } else {
            match self.target {
                ComputeTarget::Cpu => None,
                _ => match dspk_ops::base::lease::live() {
                    Ok(l) => Some(l),
                    Err(e) => return Err(fail(&mut inner, e)),
                },
            }
        };
        let runner = match chain.as_ref() {
            Some(c) => match self.runner_for(c) {
                Ok(r) => Some(r),
                Err(e) => return Err(fail(&mut inner, e.to_string())),
            },
            None => None,
        };
        let started = crate::live::unix_now_ns();
        lock(&self.timeline_bins).clear();

        let n = self.sources.len();
        let mut recorders: Vec<Option<RawRecorder>> = (0..n).map(|_| None).collect();
        let (mut folder, mut log) = (None, None);
        if request.record {
            match self.open_recording(caller, request, chain.as_ref(), &session) {
                Ok((f, l, made)) => {
                    (folder, log) = (Some(f), Some(l));
                    recorders = made.into_iter().map(Some).collect();
                }
                Err(e) => return Err(fail(&mut inner, e.to_string())),
            }
        }
        let rel = |p: &PathBuf| p.strip_prefix(&self.config.data).unwrap_or(p).to_path_buf();
        let records = folder.as_ref().map(|p| rel(p).display().to_string()).unwrap_or_default();
        let shared = Arc::new(RunShared {
            run: Mutex::new(wire::LiveRun {
                recording: request.record,
                path: records,
                label: request.label.clone(),
                notes: request.notes.clone(),
                started_unix_ns: started,
                started_source_time_ns: 0,
                head_sample: 0,
                lost_samples: 0,
                running: true,
            }),
            sources: self
                .sources
                .iter()
                .map(|slot| {
                    let chunk =
                        self.zarr_options(slot.layout.sample_rate.rate_hz(), &session.codec).chunk_samples as u64;
                    let capacity = LiveRing::capacity_for(
                        &slot.layout,
                        session.history_seconds,
                        self.config.ring.max_mb << 20,
                        2 * chunk,
                    );
                    SourceRun {
                        layout: slot.layout.clone(),
                        ring: LiveRing::new(slot.layout.clone(), capacity),
                        status: Mutex::new(wire::SourceStatus { name: slot.layout.name.clone(), ..Default::default() }),
                        raw_path: folder.as_ref().map(|f| rel(&f.join(raw_store_name(n, &slot.layout.name)))),
                        raw_bin_path: (self.config.recording.storage == StorageMode::BinThenZarr)
                            .then(|| folder.as_ref().map(|f| rel(&f.join(raw_bin_name(n, &slot.layout.name)))))
                            .flatten(),
                        overview: Mutex::new(dspk::io::live::overview::LiveOverview::new(slot.layout.channel_count())),
                    }
                })
                .collect(),
            health: Mutex::new(wire::DeviceHealth::default()),
            log: Mutex::new(log),
            folder,
            derived: Mutex::default(),
            pending_chain: Mutex::new(None),
            chain: Mutex::new(chain),
            finalize: Mutex::default(),
            session: session.clone(),
            derived_overview: Mutex::default(),
        });
        let stop = Arc::new(AtomicBool::new(false));
        let stopped_by = Arc::new(Mutex::new(String::new()));
        let mut threads = Vec::new();
        let mut runner = runner;
        for (i, (source, recorder)) in sources.into_iter().zip(recorders).enumerate() {
            let (device, shared, stop, stopped_by) = (self.clone(), shared.clone(), stop.clone(), stopped_by.clone());
            let runner = if i == chain_source { runner.take() } else { None };
            let thread = std::thread::Builder::new()
                .name(format!("dspk-device-{}", self.sources[i].layout.name))
                .spawn(move || SourceLoop::new(device, i, runner, recorder, shared).run(source, &stop, &stopped_by))
                .map_err(|e| LiveError::internal(e.to_string()))?;
            threads.push(thread);
        }
        for vsrc in video_sources {
            let (device, shared, stop) = (self.clone(), shared.clone(), stop.clone());
            let name = vsrc.meta().name.clone();
            let thread = std::thread::Builder::new()
                .name(format!("dspk-video-{name}"))
                .spawn(move || device.video_run_loop(vsrc, shared, stop))
                .map_err(|e| LiveError::internal(e.to_string()))?;
            threads.push(thread);
        }
        inner.run = Some(Run { _gpu: gpu, stop, stopped_by, threads, shared });
        Ok(())
    }

    /// A recording: its folder, the session log with its first line, and each source's raw store.
    fn open_recording(
        &self,
        caller: &Caller,
        request: &wire::Start,
        chain: Option<&LiveChain>,
        session: &wire::SessionSettings,
    ) -> DspResult<(PathBuf, SessionLog, Vec<RawRecorder>)> {
        let n = self.sources.len();
        let chain_source = chain.map(|c| self.chain_source(c)).unwrap_or(0);
        let folder = crate::device::recordings::new_or_overwrite_folder(
            &self.config.recordings_dir(),
            &request.label,
            self.config.recording.overwrite_existing,
        )?;
        let mut recorders = Vec::with_capacity(n);
        for slot in &self.sources {
            let zarr_path = folder.join(raw_store_name(n, &slot.layout.name));
            let zarr_options = self.zarr_options(slot.layout.sample_rate.rate_hz(), &session.codec);
            recorders.push(match self.config.recording.storage {
                StorageMode::BinThenZarr => {
                    let bin_path = folder.join(raw_bin_name(n, &slot.layout.name));
                    RawRecorder::Bin {
                        writer: RawBinWriter::create(
                            &bin_path,
                            &slot.layout,
                            self.config.recording.overwrite_existing,
                        )?,
                        zarr_path,
                        zarr_options,
                        delete_bin: session.delete_bin,
                        overwrite_zarr: self.config.recording.overwrite_existing,
                    }
                }
                StorageMode::ZarrDirect => {
                    RawRecorder::Zarr(LiveZarrWriter::create(&zarr_path, &slot.layout, &zarr_options)?)
                }
            });
        }
        let mut log = SessionLog::create(&folder)?;
        // The session's metadata (NWB fields) beside the data
        if !session.metadata_json.is_empty() {
            std::fs::write(folder.join("session-metadata.json"), &session.metadata_json)?;
        }
        let sources: Vec<serde_json::Value> = self
            .sources
            .iter()
            .map(|s| json!({"name": s.layout.name, "kind": s.config.kind(), "channels": s.layout.channels, "sample_rate_hz": s.layout.sample_rate.rate_hz(), "format": s.layout.format, "raw": raw_store_name(n, &s.layout.name)}))
            .collect();
        log.log(
            "start",
            json!({
                "device": {"id": self.id, "name": self.config.name, "dspk": env!("CARGO_PKG_VERSION"), "runtime": self.target.name()},
                "director": caller.name,
                "label": request.label,
                "notes": request.notes,
                "config": self.config,
                "chain": chain.and_then(|c| serde_json::from_str::<serde_json::Value>(&c.spec_json).ok()).unwrap_or_default(),
                "chain_source": self.sources.get(chain_source).map(|s| s.layout.name.as_str()).unwrap_or(""),
                "block_ms": chain.map(|c| c.block_ms).unwrap_or(0.0),
                "delay_samples": chain.map(|c| c.delay_samples).unwrap_or(0),
                "taps": chain.map(|c| c.taps.as_slice()).unwrap_or(&[]),
                "sources": sources,
            }),
        )?;
        Ok((folder, log, recorders))
    }

    /// Adds `block` to the timeline's one-second summary bins (channel 0's min, max and rms), for
    /// the morning's catch-up.
    fn add_timeline_bin(&self, layout: &LiveLayout, block: &LiveBlock) {
        let sr = layout.sample_rate.rate_hz().max(1.0) as u64;
        let bin_idx = block.first_sample / sr;
        let ch0 = layout.channels.first();
        let mut bins = lock(&self.timeline_bins);
        let sample_count = block.samples.min(256);
        let mut ch0_min = f32::INFINITY;
        let mut ch0_max = f32::NEG_INFINITY;
        let mut sum_sq = 0.0f64;
        if sample_count > 0 && !block.data.is_empty() {
            let mut decoded = vec![0.0f32; sample_count];
            let row_bytes = sample_count * layout.format.bytes();
            if row_bytes <= block.data.len() {
                let g0 = ch0.map_or(1.0, |c| c.gain);
                let o0 = ch0.map_or(0.0, |c| c.offset);
                layout.format.decode(&block.data[..row_bytes], &mut decoded, g0, o0);
                for &v in &decoded {
                    if v < ch0_min {
                        ch0_min = v;
                    }
                    if v > ch0_max {
                        ch0_max = v;
                    }
                    sum_sq += f64::from(v) * f64::from(v);
                }
            }
        }
        if !ch0_min.is_finite() {
            ch0_min = 0.0;
            ch0_max = 0.0;
        }
        let rms = if sample_count > 0 { (sum_sq / sample_count as f64).sqrt() as f32 } else { 0.0 };
        if let Some(last) = bins.last_mut().filter(|b| b.device == self.config.name && b.bin_idx == bin_idx) {
            last.end_sample = block.first_sample + block.samples as u64;
            last.min_val = last.min_val.min(ch0_min);
            last.max_val = last.max_val.max(ch0_max);
            last.rms = ((last.rms * last.rms + rms * rms) * 0.5).sqrt();
            last.dropped += block.lost_before;
        } else {
            bins.push(TimelineBinRow {
                device: self.config.name.clone(),
                bin_idx,
                start_sample: block.first_sample,
                end_sample: block.first_sample + block.samples as u64,
                min_val: ch0_min,
                max_val: ch0_max,
                rms,
                dropped: block.lost_before,
            });
        }
    }

    /// Closed loop: fires `actuator` for each crossing, here on the device, and logs each firing
    /// (turso, and the recording's session log) with its latency: from the crossing's sample (when
    /// it reached the device, the block's arrival less the samples after it) to the firing.
    fn actuate(&self, actuator: &str, events: &[dspk_ops::crossings::CrossingEvent], block: &LiveBlock, rate_hz: f64) {
        for e in events {
            let fired = lock(&self.actuators).fire(actuator, e.channel as u32, e.onset);
            let now = crate::live::unix_now_ns();
            let after = block.end_sample().saturating_sub(e.onset) as f64 / rate_hz.max(1e-9);
            let arrived = block.received_unix_ns as f64 - after * 1e9;
            let latency_ns = (now as f64 - arrived).max(0.0).round() as u64;
            match fired {
                Ok(()) => self.session_log(
                    "actuate",
                    json!({"actuator": actuator, "channel": e.channel, "sample": e.onset, "unix_ns": now, "latency_ns": latency_ns}),
                ),
                Err(reason) => self.log(wire::LogLevel::Warn, "actuate", reason),
            }
        }
    }
}

/// One source's run thread; the chain's source also runs the chain.
struct SourceLoop {
    device: Arc<LiveDevice>,
    shared: Arc<RunShared>,
    /// Its source (index into the device's).
    index: usize,
    /// It keeps the run's books (head, losses, health, status): the chain's thread, or with no
    /// chain (raw taps only) the first source's.
    leads: bool,
    gains: Vec<f32>,
    offsets: Vec<f32>,
    runner: Option<LiveRunner>,
    recorder: Option<RawRecorder>,
    state: ChainState,
}

impl SourceLoop {
    fn new(
        device: Arc<LiveDevice>,
        index: usize,
        runner: Option<LiveRunner>,
        recorder: Option<RawRecorder>,
        shared: Arc<RunShared>,
    ) -> Self {
        let channels = &device.sources[index].layout.channels;
        let gains = channels.iter().map(|c| c.gain).collect();
        let offsets = channels.iter().map(|c| c.offset).collect();
        let leads = runner.is_some() || (index == 0 && lock(&shared.chain).is_none());
        let mut state = ChainState::default();
        if let Some(r) = &runner {
            state.reset(&device, r.chain(), &shared);
        }
        Self { device, shared, index, leads, gains, offsets, runner, recorder, state }
    }

    /// Runs until `stop`, or until the source ends or something fails.
    fn run(mut self, mut source: Box<dyn LiveSource>, stop: &AtomicBool, stopped_by: &Mutex<String>) {
        let device = self.device.clone();
        let shared = self.shared.clone();
        let layout = &device.sources[self.index].layout;
        let mut latencies: VecDeque<u64> = VecDeque::with_capacity(LATENCIES_KEPT);
        let mut arrivals: VecDeque<(Instant, u64)> = VecDeque::new();
        let (mut last_data, mut last_status, mut last_heartbeat) = (None::<Instant>, Instant::now(), Instant::now());
        let started = Instant::now();
        let mut ended: Option<String> = None;

        while !stop.load(Ordering::Relaxed) {
            self.take_changed_chain();
            match source.next(SOURCE_WAIT) {
                Ok(LiveEvent::Block(block)) => {
                    last_data = Some(Instant::now());
                    arrivals.push_back((Instant::now(), block.samples as u64));
                    if self.leads && lock(&shared.run).head_sample == 0 {
                        lock(&shared.run).started_source_time_ns = block.source_time_ns;
                    }
                    if let Err(e) = self.handle_block(&block) {
                        let what = if self.runner.is_some() { "the chain failed" } else { "the recorder failed" };
                        ended = Some(format!("{what}: {e}"));
                        break;
                    }
                    let latency = crate::live::unix_now_ns().saturating_sub(block.received_unix_ns) / 1000;
                    if latencies.len() == LATENCIES_KEPT {
                        latencies.pop_front();
                    }
                    latencies.push_back(latency);
                }
                Ok(LiveEvent::Idle) => {}
                Ok(LiveEvent::Ended) => {
                    ended = Some(format!("source {} ended", layout.name));
                    break;
                }
                Err(e) => {
                    ended = Some(format!("source {} failed: {e}", layout.name));
                    break;
                }
            }
            // This source's health, every pass
            {
                let now = Instant::now();
                while arrivals.front().is_some_and(|(t, _)| now.duration_since(*t) > RATE_WINDOW) {
                    arrivals.pop_front();
                }
                let window = now.duration_since(started).min(RATE_WINDOW).as_secs_f64();
                let rate =
                    if window > 0.0 { arrivals.iter().map(|(_, n)| *n).sum::<u64>() as f64 / window } else { 0.0 };
                let counters = source.counters();
                let silent = last_data.map(|t| t.elapsed());
                let connected = silent.is_some_and(|d| d <= SILENT);
                let was = lock(&shared.sources[self.index].status).connected;
                if was && !connected {
                    device.log(
                        wire::LogLevel::Warn,
                        &format!("source:{}", layout.name),
                        format!("no data for {:.1} s", silent.unwrap_or_default().as_secs_f64()),
                    );
                }
                let mut s = lock(&shared.sources[self.index].status);
                s.connected = connected;
                s.measured_rate_hz = rate;
                s.checksum_errors = counters.checksum_errors;
                s.lost_samples = counters.lost_samples;
                s.last_data_unix_ns = match silent {
                    Some(d) => crate::live::unix_now_ns().saturating_sub(d.as_nanos() as u64),
                    None => 0,
                };
            }
            if !self.leads {
                continue;
            }
            self.report_health(&latencies);
            if last_status.elapsed() >= STATUS_EVERY {
                last_status = Instant::now();
                device.push_status();
            }
            if last_heartbeat.elapsed() >= HEARTBEAT_EVERY {
                last_heartbeat = Instant::now();
                self.log_heartbeat();
            }
        }
        self.finish(ended, stop, stopped_by);
    }

    /// A changed parameter: the new chain from the next block on (its filters start again).
    fn take_changed_chain(&mut self) {
        let Some(runner) = self.runner.as_mut() else { return };
        let Some(chain) = lock(&self.shared.pending_chain).take() else { return };
        match self.device.runner_for(&chain) {
            Ok(new) => {
                *runner = new;
                self.state.reset(&self.device, &chain, &self.shared);
                *lock(&self.shared.chain) = Some(chain);
            }
            Err(e) => self.device.log(
                wire::LogLevel::Error,
                "chain",
                format!("the changed chain could not start ({e}); the old one runs on"),
            ),
        }
    }

    /// The run's health, from the last blocks' `latencies` (µs), the ring and the chain's steps.
    fn report_health(&self, latencies: &VecDeque<u64>) {
        let source = &self.shared.sources[self.index];
        let mut h = lock(&self.shared.health);
        let mut sorted: Vec<u64> = latencies.iter().copied().collect();
        sorted.sort_unstable();
        h.block_latency_median_us = sorted.get(sorted.len() / 2).copied().unwrap_or(0) as u32;
        h.block_latency_max_us = sorted.last().copied().unwrap_or(0) as u32;
        let (held, seconds) = ring_seconds(&source.ring.stats(), source.layout.sample_rate.rate_hz());
        h.ring_seconds_held = held;
        h.ring_seconds = seconds;
        h.frames_dropped = self.device.taps.dropped();
        h.nodes = self.runner.as_ref().map(|r| self.state.node_timings(r)).unwrap_or_default();
    }

    /// A heartbeat line in the recording's session log.
    fn log_heartbeat(&self) {
        let run = lock(&self.shared.run).clone();
        let health = lock(&self.shared.health).clone();
        let sources: Vec<serde_json::Value> = self
            .shared
            .sources
            .iter()
            .map(|s| {
                let s = lock(&s.status);
                json!({"name": s.name, "connected": s.connected, "rate_hz": s.measured_rate_hz, "lost": s.lost_samples, "checksum_errors": s.checksum_errors})
            })
            .collect();
        let stored = self.recorder.as_ref().map(|r| r.stored_samples());
        if let Some(log) = lock(&self.shared.log).as_mut() {
            let _ = log.log(
                "heartbeat",
                json!({"head_sample": run.head_sample, "samples_stored": stored, "lost_samples": run.lost_samples, "ring_seconds_held": health.ring_seconds_held,
                       "block_latency_median_us": health.block_latency_median_us, "block_latency_max_us": health.block_latency_max_us,
                       "frames_dropped": health.frames_dropped, "sources": sources, "events": self.state.events_written}),
            );
        }
    }

    /// The end: closes the stores (raw.bin flushed), then writes the stop line; raw.bin becomes
    /// raw.zarr after Stop has answered (the device is FINISHING meanwhile). `ended`: why the
    /// thread ended by itself.
    fn finish(self, ended: Option<String>, stop: &AtomicBool, stopped_by: &Mutex<String>) {
        let Self { device, shared, index, leads, recorder, mut state, .. } = self;
        let stored = recorder.map(|r| r.close()).map(|closed| {
            closed.map(|(samples, job)| {
                if let Some(job) = job {
                    lock(&shared.finalize).push(job);
                }
                samples
            })
        });
        for (_, writer) in state.derived.drain() {
            let _ = writer.finish();
        }
        for (_, mut file) in state.events.drain() {
            let _ = file.flush();
        }
        if let Some(Err(e)) = &stored {
            let name = &device.sources[index].layout.name;
            device.log(wire::LogLevel::Error, "recorder", format!("{name}: the last chunk: {e}"));
        }
        if let Some(why) = &ended {
            // The other sources stop too: a run is whole
            stop.store(true, Ordering::Relaxed);
            *lock(&device.ended) = Some(why.clone());
        }
        if leads {
            lock(&shared.run).running = false;
            let run = lock(&shared.run).clone();
            let by = lock(stopped_by).clone();
            let reason = ended.clone().unwrap_or_else(|| format!("stopped by {by}"));
            if let Some(log) = lock(&shared.log).as_mut() {
                let stored = match &stored {
                    Some(Ok(n)) => json!(n),
                    Some(Err(e)) => json!(format!("error: {e}")),
                    None => json!(null),
                };
                let _ = log.log("stop", json!({"reason": reason, "head_sample": run.head_sample, "samples_stored": stored, "lost_samples": run.lost_samples, "events": state.events_written}));
            }
        }
        if ended.is_some() {
            // Tell the device from another thread: reaping joins this one
            std::thread::spawn(move || device.reap());
        }
    }

    /// One block: kept, recorded and published, then through the chain and its taps.
    fn handle_block(&mut self, block: &LiveBlock) -> DspResult<()> {
        let device = self.device.clone();
        let source = &self.shared.sources[self.index];
        let layout = &device.sources[self.index].layout;
        block.check(layout)?;
        if block.lost_before > 0 {
            if let Some(log) = lock(&self.shared.log).as_mut() {
                let _ = log.log(
                    "gap",
                    json!({"sample": block.first_sample, "lost_samples": block.lost_before, "source": layout.name}),
                );
            }
            if self.leads {
                lock(&self.shared.run).lost_samples += block.lost_before;
            }
        }
        device.add_timeline_bin(layout, block);
        let block = Arc::new(block.clone());
        source.ring.push(block.clone());
        // Its min / max columns, for views zoomed out over the run
        let all: Vec<usize> = (0..layout.channel_count()).collect();
        if let Some(values) = source.ring.read(&all, block.first_sample..block.end_sample()) {
            lock(&source.overview).push(block.first_sample, &values, block.samples);
        }
        if let Some(rec) = self.recorder.as_mut() {
            rec.push(&block)?;
        }
        device.taps.publish(
            &layout.name,
            layout.channel_count(),
            block.first_sample,
            block.samples,
            block.source_time_ns,
            block.lost_before,
            TapData::Stored { bytes: &block.data, format: layout.format, gains: &self.gains, offsets: &self.offsets },
        );
        let Some(runner) = self.runner.as_mut() else {
            // Raw taps only: the head is this source's
            if self.leads {
                lock(&self.shared.run).head_sample = block.end_sample();
            }
            return Ok(());
        };
        let outputs = runner.process(&block.data, block.samples, block.first_sample)?;
        for output in outputs {
            match output {
                TapOutput::Samples { tap, first_sample, samples, channels, values } => {
                    device.taps.publish(
                        &self.state.names[tap],
                        channels,
                        first_sample,
                        samples,
                        block.source_time_ns,
                        block.lost_before,
                        TapData::Values(&values),
                    );
                    let derived = LiveBlock {
                        first_sample,
                        samples,
                        source_time_ns: block.source_time_ns,
                        received_unix_ns: block.received_unix_ns,
                        lost_before: 0,
                        data: values.iter().flat_map(|v| v.to_le_bytes()).collect(),
                    };
                    self.keep_samples(tap, channels, &values, derived)?;
                }
                TapOutput::Events { tap, events } => self.publish_events(&block, tap, &events)?,
            }
        }
        lock(&self.shared.run).head_sample = block.end_sample();
        Ok(())
    }

    /// Whether the chain's tap `tap` is recorded in this run.
    fn records(&self, tap: usize) -> bool {
        lock(&self.shared.run).recording && self.runner.as_ref().is_some_and(|r| r.chain().taps[tap].record)
    }

    /// A signal tap's block kept: in its ring, in its min / max columns, and in its store when it
    /// is recorded.
    fn keep_samples(&mut self, tap: usize, channels: usize, values: &[f32], block: LiveBlock) -> DspResult<()> {
        if let Some(ring) = self.state.rings.get(&tap) {
            ring.push(Arc::new(block.clone()));
        }
        // Its min / max columns, as a source's, for views zoomed out (a heatmap)
        lock(&self.shared.derived_overview)
            .entry(self.state.names[tap].clone())
            .or_insert_with(|| dspk::io::live::overview::LiveOverview::new(channels))
            .push(block.first_sample, values, block.samples);
        if self.records(tap) { self.record_derived(tap, &block) } else { Ok(()) }
    }

    /// The events a tap found in `block`: counted, fired (closed loop), published, and recorded.
    fn publish_events(
        &mut self,
        block: &LiveBlock,
        tap: usize,
        events: &[dspk_ops::crossings::CrossingEvent],
    ) -> DspResult<()> {
        let Some(runner) = &self.runner else { return Ok(()) };
        self.state.count_events(&runner.chain().taps[tap].node, events.len());
        if events.is_empty() {
            return Ok(());
        }
        let rate_hz = self.shared.sources[self.index].layout.sample_rate.rate_hz();
        if let Some(actuator) = &runner.chain().actuate {
            self.device.actuate(actuator, events, block, rate_hz);
        }
        let pairs: Vec<(u64, u32)> = events.iter().map(|e| (e.onset, e.channel as u32)).collect();
        let name = self.state.names[tap].clone();
        self.device.taps.publish(
            &name,
            self.state.taps[tap].channels.len(),
            block.first_sample,
            block.samples,
            block.source_time_ns,
            0,
            TapData::Events(&pairs),
        );
        if self.records(tap)
            && let Some(folder) = &self.shared.folder
        {
            // Events in a binary file of their own (events_file: 32 bytes each)
            let file = match self.state.events.entry(tap) {
                std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
                std::collections::hash_map::Entry::Vacant(v) => {
                    let path = folder.join(format!("{}.events.bin", crate::device::recordings::safe_label(&name)));
                    v.insert(EventsWriter::create(&path, &name, rate_hz)?)
                }
            };
            file.push(events)?;
            file.flush()?;
            self.state.events_written += events.len() as u64;
        }
        Ok(())
    }

    /// A derived tap recorded next to the raw data (`<tap>.zarr`, float32).
    fn record_derived(&mut self, tap: usize, block: &LiveBlock) -> DspResult<()> {
        let state = &mut self.state;
        if !state.derived.contains_key(&tap) {
            let Some(folder) = &self.shared.folder else { return Ok(()) };
            let layout = &state.layouts[tap];
            let name = crate::device::recordings::safe_label(&layout.name);
            let writer = LiveZarrWriter::create(
                &folder.join(format!("{name}.zarr")),
                layout,
                &self.device.zarr_options(layout.sample_rate.rate_hz(), &self.shared.session.codec),
            )?;
            state.derived.insert(tap, writer);
        }
        state.derived.get_mut(&tap).expect("made above").push(block)
    }
}

/// Seconds of data a ring holds now, and when full, at `rate_hz`.
fn ring_seconds(stats: &dspk::io::live::RingStats, rate_hz: f64) -> (f32, f32) {
    if rate_hz <= 0.0 {
        return (0.0, 0.0);
    }
    ((stats.samples as f64 / rate_hz) as f32, (stats.capacity as f64 / rate_hz) as f32)
}
