use super::*;
use crate::device::events_file::EventsWriter;

/// Hot-path raw recorder for one source: either flat sequential `raw.bin` finalized to compressed
/// `raw.zarr` at session end, or direct inline Zarr chunks.
pub(super) enum RawRecorder {
    Bin { writer: RawBinWriter, zarr_path: PathBuf, zarr_options: ZarrOptions, delete_bin: bool, overwrite_zarr: bool },
    Zarr(LiveZarrWriter),
}

impl RawRecorder {
    fn push(&mut self, block: &LiveBlock) -> DspResult<()> {
        match self {
            RawRecorder::Bin { writer, .. } => writer.push(block),
            RawRecorder::Zarr(writer) => writer.push(block),
        }
    }

    fn stored_samples(&self) -> u64 {
        match self {
            RawRecorder::Bin { writer, .. } => writer.stored_samples(),
            RawRecorder::Zarr(writer) => writer.stored_samples(),
        }
    }

    /// Closes the store (fast: the last bytes flushed); a `raw.bin` still to become `raw.zarr` is
    /// returned as a job for after Stop has answered.
    fn close(self) -> DspResult<(u64, Option<Finalize>)> {
        match self {
            RawRecorder::Zarr(writer) => Ok((writer.finish()?, None)),
            RawRecorder::Bin { writer, zarr_path, zarr_options, delete_bin, overwrite_zarr } => {
                let bin_path = writer.path().to_path_buf();
                let layout = writer.layout().clone();
                let samples = writer.finish()?;
                Ok((samples, Some(Finalize { bin_path, zarr_path, layout, zarr_options, delete_bin, overwrite_zarr })))
            }
        }
    }
}

/// A recording's `raw.bin` to write as `raw.zarr` (and check, and maybe delete), after the run.
pub(super) struct Finalize {
    bin_path: PathBuf,
    zarr_path: PathBuf,
    layout: LiveLayout,
    zarr_options: ZarrOptions,
    delete_bin: bool,
    overwrite_zarr: bool,
}

impl Finalize {
    /// Writes it, and says so in the session log.
    pub(super) fn run(self, log: &Mutex<Option<SessionLog>>) -> DspResult<()> {
        let report = finalize_bin_to_zarr(
            &self.bin_path,
            &self.zarr_path,
            &self.layout,
            &self.zarr_options,
            self.delete_bin,
            self.overwrite_zarr,
        )?;
        if let Some(session_log) = lock(log).as_mut() {
            let _ = session_log.log(
                "finalized",
                json!({
                    "source": self.layout.name,
                    "samples": report.samples,
                    "raw_bin_bytes": report.raw_bin_bytes,
                    "zarr_bytes": report.zarr_bytes,
                    "compression_ratio": report.compression_ratio,
                    "bin_deleted": report.bin_deleted,
                }),
            );
        }
        Ok(())
    }
}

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

        // A recording: its folder, each source's raw store, the session log's first line
        let n = self.sources.len();
        let mut recorders: Vec<Option<RawRecorder>> = (0..n).map(|_| None).collect();
        let (folder, log) = if request.record {
            let made = (|| -> DspResult<(PathBuf, SessionLog)> {
                let folder = crate::device::recordings::new_or_overwrite_folder(
                    &self.config.recordings_dir(),
                    &request.label,
                    self.config.recording.overwrite_existing,
                )?;
                for (i, slot) in self.sources.iter().enumerate() {
                    let zarr_path = folder.join(raw_store_name(n, &slot.layout.name));
                    let zarr_options = self.zarr_options(slot.layout.sample_rate.rate_hz(), &session.codec);
                    recorders[i] = Some(match self.config.recording.storage {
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
                        "chain": chain.as_ref().and_then(|c| serde_json::from_str::<serde_json::Value>(&c.spec_json).ok()).unwrap_or_default(),
                        "chain_source": self.sources.get(chain_source).map(|s| s.layout.name.as_str()).unwrap_or(""),
                        "block_ms": chain.as_ref().map(|c| c.block_ms).unwrap_or(0.0),
                        "delay_samples": chain.as_ref().map(|c| c.delay_samples).unwrap_or(0),
                        "taps": chain.as_ref().map(|c| c.taps.as_slice()).unwrap_or(&[]),
                        "sources": sources,
                    }),
                )?;
                Ok((folder, log))
            })();
            match made {
                Ok((f, l)) => (Some(f), Some(l)),
                Err(e) => return Err(fail(&mut inner, e.to_string())),
            }
        } else {
            (None, None)
        };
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
                .spawn(move || device.run_loop(i, source, runner, recorder, shared, stop, stopped_by))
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

    /// One source's run thread; the chain's source also runs the chain.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_loop(
        self: Arc<Self>,
        index: usize,
        mut source: Box<dyn LiveSource>,
        mut runner: Option<LiveRunner>,
        mut recorder: Option<RawRecorder>,
        shared: Arc<RunShared>,
        stop: Arc<AtomicBool>,
        stopped_by: Arc<Mutex<String>>,
    ) {
        let layout = self.sources[index].layout.clone();
        let is_chain = runner.is_some();
        // The thread that keeps the run's books (head, losses, health, status): the chain's, or
        // with no chain (raw taps only) the first source's
        let leads = is_chain || (index == 0 && lock(&shared.chain).is_none());
        let gains: Vec<f32> = layout.channels.iter().map(|c| c.gain).collect();
        let offsets: Vec<f32> = layout.channels.iter().map(|c| c.offset).collect();
        let mut state = ChainState::default();
        if let Some(r) = &runner {
            state.reset(&self, r.chain(), &shared);
        }
        let mut latencies: VecDeque<u64> = VecDeque::with_capacity(LATENCIES_KEPT);
        let mut arrivals: VecDeque<(Instant, u64)> = VecDeque::new();
        let (mut last_data, mut last_status, mut last_heartbeat) = (None::<Instant>, Instant::now(), Instant::now());
        let started = Instant::now();
        let mut ended: Option<String> = None;

        while !stop.load(Ordering::Relaxed) {
            // A changed parameter: the new chain from the next block on (its filters start again)
            if let Some(r) = runner.as_mut() {
                let pending = lock(&shared.pending_chain).take();
                if let Some(chain) = pending {
                    match self.runner_for(&chain) {
                        Ok(new) => {
                            *r = new;
                            state.reset(&self, &chain, &shared);
                            *lock(&shared.chain) = Some(chain);
                        }
                        Err(e) => self.log(
                            wire::LogLevel::Error,
                            "chain",
                            format!("the changed chain could not start ({e}); the old one runs on"),
                        ),
                    }
                }
            }
            match source.next(SOURCE_WAIT) {
                Ok(LiveEvent::Block(block)) => {
                    last_data = Some(Instant::now());
                    arrivals.push_back((Instant::now(), block.samples as u64));
                    if leads && lock(&shared.run).head_sample == 0 {
                        lock(&shared.run).started_source_time_ns = block.source_time_ns;
                    }
                    if let Err(e) = self.handle_block(
                        index,
                        leads,
                        &block,
                        &shared,
                        runner.as_mut(),
                        recorder.as_mut(),
                        &mut state,
                        &gains,
                        &offsets,
                    ) {
                        ended =
                            Some(format!("{}: {e}", if is_chain { "the chain failed" } else { "the recorder failed" }));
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
                let was = lock(&shared.sources[index].status).connected;
                if was && !connected {
                    self.log(
                        wire::LogLevel::Warn,
                        &format!("source:{}", layout.name),
                        format!("no data for {:.1} s", silent.unwrap_or_default().as_secs_f64()),
                    );
                }
                let mut s = lock(&shared.sources[index].status);
                s.connected = connected;
                s.measured_rate_hz = rate;
                s.checksum_errors = counters.checksum_errors;
                s.lost_samples = counters.lost_samples;
                s.last_data_unix_ns = match silent {
                    Some(d) => crate::live::unix_now_ns().saturating_sub(d.as_nanos() as u64),
                    None => 0,
                };
            }
            if !leads {
                continue;
            }
            {
                let mut h = lock(&shared.health);
                let mut sorted: Vec<u64> = latencies.iter().copied().collect();
                sorted.sort_unstable();
                h.block_latency_median_us = sorted.get(sorted.len() / 2).copied().unwrap_or(0) as u32;
                h.block_latency_max_us = sorted.last().copied().unwrap_or(0) as u32;
                let (held, seconds) = ring_seconds(&shared.sources[index].ring.stats(), layout.sample_rate.rate_hz());
                h.ring_seconds_held = held;
                h.ring_seconds = seconds;
                h.frames_dropped = self.taps.dropped();
                h.nodes = runner.as_ref().map(|r| node_timings(r, &state)).unwrap_or_default();
            }
            if last_status.elapsed() >= STATUS_EVERY {
                last_status = Instant::now();
                self.push_status();
            }
            if last_heartbeat.elapsed() >= HEARTBEAT_EVERY {
                last_heartbeat = Instant::now();
                let run = lock(&shared.run).clone();
                let health = lock(&shared.health).clone();
                let sources: Vec<serde_json::Value> = shared
                    .sources
                    .iter()
                    .map(|s| {
                        let s = lock(&s.status);
                        json!({"name": s.name, "connected": s.connected, "rate_hz": s.measured_rate_hz, "lost": s.lost_samples, "checksum_errors": s.checksum_errors})
                    })
                    .collect();
                let stored = recorder.as_ref().map(|r| r.stored_samples());
                if let Some(log) = lock(&shared.log).as_mut() {
                    let _ = log.log(
                        "heartbeat",
                        json!({"head_sample": run.head_sample, "samples_stored": stored, "lost_samples": run.lost_samples, "ring_seconds_held": health.ring_seconds_held,
                               "block_latency_median_us": health.block_latency_median_us, "block_latency_max_us": health.block_latency_max_us,
                               "frames_dropped": health.frames_dropped, "sources": sources, "events": state.events_written}),
                    );
                }
            }
        }

        // End: close the stores (raw.bin flushed), then write the stop line; raw.bin becomes
        // raw.zarr after Stop has answered (the device is FINISHING meanwhile)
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
            self.log(wire::LogLevel::Error, "recorder", format!("{}: the last chunk: {e}", layout.name));
        }
        if let Some(why) = &ended {
            // The other sources stop too: a run is whole
            stop.store(true, Ordering::Relaxed);
            *lock(&self.ended) = Some(why.clone());
        }
        if leads {
            lock(&shared.run).running = false;
            let run = lock(&shared.run).clone();
            let by = lock(&stopped_by).clone();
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
            let device = self.clone();
            std::thread::spawn(move || device.reap());
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn handle_block(
        &self,
        index: usize,
        leads: bool,
        block: &LiveBlock,
        shared: &RunShared,
        runner: Option<&mut LiveRunner>,
        recorder: Option<&mut RawRecorder>,
        state: &mut ChainState,
        gains: &[f32],
        offsets: &[f32],
    ) -> DspResult<()> {
        let layout = &self.sources[index].layout;
        block.check(layout)?;
        if block.lost_before > 0 {
            if let Some(log) = lock(&shared.log).as_mut() {
                let _ = log.log(
                    "gap",
                    json!({"sample": block.first_sample, "lost_samples": block.lost_before, "source": layout.name}),
                );
            }
            if leads {
                lock(&shared.run).lost_samples += block.lost_before;
            }
        }
        // Lightweight 1-second Timeline summary bin (channel 0 min/max/rms) for morning catch-up.
        let sr = layout.sample_rate.rate_hz().max(1.0) as u64;
        let bin_idx = block.first_sample / sr;
        {
            let mut bins = lock(&self.timeline_bins);
            let sample_count = block.samples.min(256);
            let mut ch0_min = f32::INFINITY;
            let mut ch0_max = f32::NEG_INFINITY;
            let mut sum_sq = 0.0f64;
            if sample_count > 0 && !block.data.is_empty() {
                let mut decoded = vec![0.0f32; sample_count];
                let row_bytes = sample_count * layout.format.bytes();
                if row_bytes <= block.data.len() {
                    let g0 = gains.first().copied().unwrap_or(1.0);
                    let o0 = offsets.first().copied().unwrap_or(0.0);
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
        let block = Arc::new(block.clone());
        shared.sources[index].ring.push(block.clone());
        // Its min / max columns, for views zoomed out over the run
        let all: Vec<usize> = (0..layout.channel_count()).collect();
        if let Some(values) = shared.sources[index].ring.read(&all, block.first_sample..block.end_sample()) {
            lock(&shared.sources[index].overview).push(block.first_sample, &values, block.samples);
        }
        if let Some(rec) = recorder {
            rec.push(&block)?;
        }
        self.taps.publish(
            &layout.name,
            layout.channel_count(),
            block.first_sample,
            block.samples,
            block.source_time_ns,
            block.lost_before,
            TapData::Stored { bytes: &block.data, format: layout.format, gains, offsets },
        );
        let Some(runner) = runner else {
            // Raw taps only: the head is this source's
            if leads {
                lock(&shared.run).head_sample = block.end_sample();
            }
            return Ok(());
        };
        let recording = lock(&shared.run).recording;
        let outputs = runner.process(&block.data, block.samples, block.first_sample)?;
        for output in outputs {
            match output {
                TapOutput::Samples { tap, first_sample, samples, channels, values } => {
                    let name = state.names[tap].clone();
                    self.taps.publish(
                        &name,
                        channels,
                        first_sample,
                        samples,
                        block.source_time_ns,
                        block.lost_before,
                        TapData::Values(&values),
                    );
                    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
                    let derived = LiveBlock {
                        first_sample,
                        samples,
                        source_time_ns: block.source_time_ns,
                        received_unix_ns: block.received_unix_ns,
                        lost_before: 0,
                        data: bytes,
                    };
                    if let Some(ring) = state.rings.get(&tap) {
                        ring.push(Arc::new(derived.clone()));
                    }
                    // Its min / max columns, as a source's, for views zoomed out (a heatmap)
                    lock(&shared.derived_overview)
                        .entry(name.clone())
                        .or_insert_with(|| dspk::io::live::overview::LiveOverview::new(channels))
                        .push(first_sample, &values, samples);
                    if recording && runner.chain().taps[tap].record {
                        self.record_derived(state, tap, shared, &derived)?;
                    }
                }
                TapOutput::Events { tap, events } => {
                    let node = runner.chain().taps[tap].node.clone();
                    state.count_events(&node, events.len());
                    if events.is_empty() {
                        continue;
                    }
                    if let Some(actuator) = runner.chain().actuate.clone() {
                        self.actuate(&actuator, &events, &block, layout.sample_rate.rate_hz());
                    }
                    let pairs: Vec<(u64, u32)> = events.iter().map(|e| (e.onset, e.channel as u32)).collect();
                    let name = state.names[tap].clone();
                    let channels = state.taps[tap].channels.len();
                    self.taps.publish(
                        &name,
                        channels,
                        block.first_sample,
                        block.samples,
                        block.source_time_ns,
                        0,
                        TapData::Events(&pairs),
                    );
                    if recording
                        && runner.chain().taps[tap].record
                        && let Some(folder) = &shared.folder
                    {
                        // Events in a binary file of their own (events_file: 32 bytes each)
                        let file = match state.events.entry(tap) {
                            std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
                            std::collections::hash_map::Entry::Vacant(v) => {
                                let path =
                                    folder.join(format!("{}.events.bin", crate::device::recordings::safe_label(&name)));
                                v.insert(EventsWriter::create(&path, &name, layout.sample_rate.rate_hz())?)
                            }
                        };
                        file.push(&events)?;
                        file.flush()?;
                        state.events_written += events.len() as u64;
                    }
                }
            }
        }
        lock(&shared.run).head_sample = block.end_sample();
        Ok(())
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

    /// A derived tap recorded next to the raw data (`<tap>.zarr`, float32).
    pub(super) fn record_derived(
        &self,
        state: &mut ChainState,
        tap: usize,
        shared: &RunShared,
        block: &LiveBlock,
    ) -> DspResult<()> {
        if !state.derived.contains_key(&tap) {
            let Some(folder) = &shared.folder else { return Ok(()) };
            let layout = state.layouts[tap].clone();
            let name = crate::device::recordings::safe_label(&layout.name);
            let writer = LiveZarrWriter::create(
                &folder.join(format!("{name}.zarr")),
                &layout,
                &self.zarr_options(layout.sample_rate.rate_hz(), &shared.session.codec),
            )?;
            state.derived.insert(tap, writer);
        }
        state.derived.get_mut(&tap).expect("made above").push(block)
    }
    /// Paced zero-transcode H.264 video publisher thread (`TAP_KIND_VIDEO`).
    /// Transmits zero bytes when no client is subscribed; drops oldest frames for slow clients.
    pub(super) fn video_run_loop(
        self: Arc<Self>,
        mut source: Mp4AnnexBSource,
        shared: Arc<RunShared>,
        stop: Arc<AtomicBool>,
    ) {
        let tap_name = source.meta().name.clone();
        let started = Instant::now();
        let mut last_bin_sec = u64::MAX;
        let mut frames_in_sec = 0u64;
        // A video-only device: this thread keeps the run's books and pushes the status
        let leads = self.sources.is_empty() && self.videos.first().is_some_and(|v| v.config.name == tap_name);
        let mut last_status = Instant::now();
        let mut arrivals: VecDeque<(Instant, u64)> = VecDeque::new();
        while !stop.load(Ordering::Relaxed) {
            let frame = match source.next_frame() {
                Ok(Some(f)) => f,
                Ok(None) => break,
                Err(e) => {
                    self.log(wire::LogLevel::Error, &format!("video:{tap_name}"), e.to_string());
                    break;
                }
            };
            // Hybrid sleep + 250 µs micro-spin pacing to eliminate Linux hrtimer wake-up jitter.
            let target = Duration::from_nanos(frame.pts_ns);
            let spin_guard = Duration::from_micros(250);
            loop {
                if stop.load(Ordering::Relaxed) {
                    break;
                }
                let elapsed = started.elapsed();
                if elapsed >= target {
                    break;
                }
                let rem = target - elapsed;
                if rem > spin_guard {
                    std::thread::sleep((rem - spin_guard).min(Duration::from_millis(4)));
                } else {
                    std::hint::spin_loop();
                }
            }
            if stop.load(Ordering::Relaxed) {
                break;
            }
            self.taps.publish_video(&tap_name, frame.index, frame.pts_ns, frame.keyframe, &frame.bytes);
            if leads {
                lock(&shared.run).head_sample = frame.index + 1;
            }
            {
                let now = Instant::now();
                arrivals.push_back((now, frame.bytes.len() as u64));
                while arrivals.front().is_some_and(|(t, _)| now.duration_since(*t) > RATE_WINDOW) {
                    arrivals.pop_front();
                }
                let window = now.duration_since(started).min(RATE_WINDOW).as_secs_f64().max(1e-3);
                let mut h = lock(&shared.health);
                h.video_frames += 1;
                h.video_fps = arrivals.len() as f64 / window;
                if self.sources.is_empty() {
                    h.throughput_bytes_per_s = arrivals.iter().map(|(_, b)| *b).sum::<u64>() as f64 / window;
                    h.frames_dropped = self.taps.dropped();
                }
            }
            if leads && last_status.elapsed() >= STATUS_EVERY {
                last_status = Instant::now();
                self.push_status();
            }
            let sec = frame.pts_ns / 1_000_000_000;
            frames_in_sec += 1;
            if sec != last_bin_sec {
                last_bin_sec = sec;
                let mut bins = lock(&self.timeline_bins);
                bins.push(TimelineBinRow {
                    device: self.config.name.clone(),
                    bin_idx: sec,
                    start_sample: frame.index,
                    end_sample: frame.index + 1,
                    min_val: 0.0,
                    max_val: frames_in_sec as f32,
                    rms: frame.bytes.len() as f32,
                    dropped: 0,
                });
                frames_in_sec = 0;
            }
        }
        if leads {
            lock(&shared.run).running = false;
        }
    }
}

/// Seconds of data a ring holds now, and when full, at `rate_hz`.
fn ring_seconds(stats: &dspk::io::live::RingStats, rate_hz: f64) -> (f32, f32) {
    if rate_hz <= 0.0 {
        return (0.0, 0.0);
    }
    ((stats.samples as f64 / rate_hz) as f32, (stats.capacity as f64 / rate_hz) as f32)
}

/// Each step's time per block, from the runner's own measures, and the events its taps emit.
fn node_timings(runner: &LiveRunner, state: &ChainState) -> Vec<wire::NodeTiming> {
    runner
        .step_timings()
        .into_iter()
        .map(|(node, median_us, max_us)| wire::NodeTiming {
            events_per_s: state.events_rate.get(&node).copied().unwrap_or(0.0),
            node,
            median_us,
            max_us,
        })
        .collect()
}

/// What the chain's thread keeps about the chain's taps.
#[derive(Default)]
pub(super) struct ChainState {
    names: Vec<String>,
    taps: Vec<wire::TapInfo>,
    layouts: Vec<LiveLayout>,
    rings: HashMap<usize, Arc<LiveRing>>,
    derived: HashMap<usize, LiveZarrWriter>,
    events: HashMap<usize, EventsWriter>,
    events_written: u64,
    /// Events each step emitted over the last seconds (arrival, count), and their rate per second.
    events_seen: HashMap<String, VecDeque<(Instant, usize)>>,
    events_rate: HashMap<String, f64>,
}

impl ChainState {
    /// `node` emitted `n` events now.
    fn count_events(&mut self, node: &str, n: usize) {
        let now = Instant::now();
        let seen = self.events_seen.entry(node.to_string()).or_default();
        seen.push_back((now, n));
        while seen.front().is_some_and(|(t, _)| now.duration_since(*t) > RATE_WINDOW) {
            seen.pop_front();
        }
        let span = seen.front().map_or(0.0, |(t, _)| now.duration_since(*t).as_secs_f64()).max(1.0);
        let total: usize = seen.iter().map(|(_, n)| n).sum();
        self.events_rate.insert(node.to_string(), total as f64 / span);
    }
}

impl ChainState {
    /// For `chain` (a new one: rings, names and layouts made again; recorded stores stay open).
    pub(super) fn reset(&mut self, device: &LiveDevice, chain: &LiveChain, shared: &RunShared) {
        let src = &device.sources[device.chain_source(chain)].layout;
        self.names = chain.taps.iter().map(|t| t.name.clone()).collect();
        self.taps = device.chain_taps(chain);
        let unit = src.channels.first().map(|c| c.unit.clone()).unwrap_or_default();
        self.layouts = self
            .taps
            .iter()
            .map(|t| LiveLayout {
                name: t.name.clone(),
                channels: t
                    .channels
                    .iter()
                    .map(|c| dspk_ops::base::ChannelInfo {
                        name: c.name.clone(),
                        gain: 1.0,
                        offset: 0.0,
                        unit: unit.clone(),
                    })
                    .collect(),
                sample_rate: src.sample_rate,
                format: SampleFormat::F32,
            })
            .collect();
        self.rings = chain
            .taps
            .iter()
            .enumerate()
            .filter(|(_, t)| t.kind == LiveTapKind::Samples)
            .map(|(i, _)| {
                let capacity =
                    LiveRing::capacity_for(&self.layouts[i], DERIVED_RING_SECONDS, device.config.ring.max_mb << 20, 1);
                (i, Arc::new(LiveRing::new(self.layouts[i].clone(), capacity)))
            })
            .collect();
        let mut derived = lock(&shared.derived);
        derived.clear();
        for (i, ring) in &self.rings {
            derived.insert(self.names[*i].clone(), ring.clone());
        }
    }
}
