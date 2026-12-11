use super::*;

impl Device for LiveDevice {
    fn info(&self) -> wire::DeviceInfo {
        wire::DeviceInfo {
            id: self.id.clone(),
            name: self.config.name.clone(),
            version: env!("CARGO_PKG_VERSION").into(),
            runtime: self.target.name().into(),
            sources: self
                .sources
                .iter()
                .map(|s| {
                    let h = header_of(&s.layout);
                    wire::SourceInfo {
                        name: s.layout.name.clone(),
                        kind: s.config.kind().into(),
                        channels: h.channels,
                        sample_rate_hz: h.sample_rate_hz,
                        format: h.format,
                    }
                })
                .collect(),
            status: Some(self.status()),
        }
    }

    fn status(&self) -> wire::DeviceStatus {
        let mut inner = lock(&self.inner);
        let now = Instant::now();
        let director = inner.director.holder(now).unwrap_or("").to_string();
        let kept = inner.director.kept_until().map_or(0, |until| {
            let left = until.saturating_duration_since(now);
            crate::live::unix_now_ns() + left.as_nanos() as u64
        });
        let shared = inner.run.as_ref().map(|r| r.shared.clone()).or_else(|| inner.last.clone());
        let chain = inner.chain.as_ref().map(|c| {
            let mut info = self.chain_info(c);
            info.taps = self.taps.taps();
            info
        });
        let session = inner.session.clone();
        let sources: Vec<wire::SourceStatus> = shared
            .as_ref()
            .map(|s| s.sources.iter().map(|src| lock(&src.status).clone()).collect())
            .unwrap_or_default();
        let health = shared.as_ref().map(|s| {
            let mut h = lock(&s.health).clone();
            // Bytes acquired per second: the sources' measured rates (videos add their own)
            let samples: f64 = sources
                .iter()
                .zip(&self.sources)
                .map(|(st, slot)| {
                    st.measured_rate_hz * slot.layout.channel_count() as f64 * slot.layout.format.bytes() as f64
                })
                .sum();
            if !self.sources.is_empty() {
                h.throughput_bytes_per_s += samples;
            }
            h.disk_free_bytes = disk_free(&self.config.recordings_dir());
            h
        });
        wire::DeviceStatus {
            state: inner.lifecycle.state() as i32,
            message: inner.lifecycle.message().to_string(),
            director,
            director_kept_until_unix_ns: kept,
            chain,
            run: shared.as_ref().map(|s| lock(&s.run).clone()),
            sources,
            health,
            taps: self.taps.taps(),
            session: Some(session),
        }
    }

    fn events(&self) -> broadcast::Receiver<wire::DeviceEvent> {
        self.events.subscribe()
    }

    fn connected(&self, caller: &Caller) {
        {
            let mut inner = lock(&self.inner);
            *inner.connected.entry(caller.name.clone()).or_default() += 1;
            inner.director.connected(&caller.name, Instant::now());
        }
        self.session_log("client", json!({"client": caller.name, "event": "connected"}));
        self.push_status();
    }

    fn disconnected(&self, caller: &Caller) {
        {
            let mut inner = lock(&self.inner);
            let gone = match inner.connected.get_mut(&caller.name) {
                Some(n) if *n > 1 => {
                    *n -= 1;
                    false
                }
                _ => {
                    inner.connected.remove(&caller.name);
                    true
                }
            };
            if gone {
                inner.director.disconnected(&caller.name, Instant::now());
            }
        }
        lock(&self.clock_logged).remove(&caller.name);
        self.session_log("client", json!({"client": caller.name, "event": "disconnected"}));
        self.push_status();
    }

    fn configure(&self, caller: &Caller, request: wire::ConfigureChain) -> LiveResult<wire::ConfigureResult> {
        self.reap();
        let checked = self.check_chain(&request.spec_json);
        let refusals = |r: &Vec<Refusal>| {
            r.iter()
                .map(|r| wire::Refusal { node: r.node.clone(), op: r.op.clone(), reason: r.reason.clone() })
                .collect::<Vec<_>>()
        };
        if request.dry_run {
            let (refused, chain) = match &checked {
                Ok(chain) => (Vec::new(), Some(self.chain_info(chain))),
                Err(r) => (refusals(r), None),
            };
            return Ok(wire::ConfigureResult { refusals: refused, chain, status: Some(self.status()) });
        }
        let rev_committed = {
            let mut inner = lock(&self.inner);
            Self::require_director(&mut inner, caller)?;
            let active_run = inner.run.as_ref().map(|r| r.shared.clone());
            if let Some(shared) = active_run {
                let run = lock(&shared.run).clone();
                if run.recording {
                    return Err(LiveError::wrong_state(
                        "topology is locked during Recording: adjust scalar parameters with set_parameter or stop recording first",
                    ));
                }
                // Preview mode: allow hot-swapping a valid causal chain without stopping preview
                match &checked {
                    Ok(chain) => {
                        self.taps.set_taps(self.raw_taps().into_iter().chain(self.chain_taps(chain)).collect());
                        inner.chain = Some(chain.clone());
                        *lock(&shared.pending_chain) = Some(chain.clone());
                        let summary = format!("hot-swapped {}-step chain in preview", chain.steps.len());
                        let diff = chain.steps.iter().map(|s| format!("+ {}: {}", s.node, s.op)).collect();
                        Some(inner.revisions.commit(
                            &chain.spec_json,
                            run.head_sample,
                            crate::live::unix_now_ns(),
                            &caller.name,
                            "deposit_program",
                            summary,
                            diff,
                        ))
                    }
                    Err(_) => None,
                }
            } else {
                inner.lifecycle.begin_configure()?;
                match &checked {
                    Ok(chain) => {
                        self.taps.set_taps(self.raw_taps().into_iter().chain(self.chain_taps(chain)).collect());
                        inner.chain = Some(chain.clone());
                        inner.lifecycle.end_configure(true, format!("chain configured by {}", caller.name));
                        let summary = format!("deposited {}-step causal chain", chain.steps.len());
                        let diff = chain.steps.iter().map(|s| format!("+ {}: {}", s.node, s.op)).collect();
                        Some(inner.revisions.commit(
                            &chain.spec_json,
                            0,
                            crate::live::unix_now_ns(),
                            &caller.name,
                            "deposit_program",
                            summary,
                            diff,
                        ))
                    }
                    Err(r) => {
                        inner.lifecycle.end_configure(false, format!("chain refused: {} node(s)", r.len()));
                        None
                    }
                }
            }
        };
        if let Some(rev) = &rev_committed {
            self.session_log("revision", json!({"revision": rev}));
            if let Ok(chain) = &checked {
                self.store_revision(rev, &chain.spec_json);
            }
        }
        match &checked {
            Ok(chain) => self.log(
                wire::LogLevel::Info,
                "device",
                format!(
                    "{} configured a chain: {} steps, taps {:?}, delay {} samples",
                    caller.name,
                    chain.steps.len(),
                    chain.taps.iter().map(|t| &t.name).collect::<Vec<_>>(),
                    chain.delay_samples
                ),
            ),
            Err(r) => self.log(
                wire::LogLevel::Info,
                "device",
                format!("{} sent a chain that was refused ({} node(s))", caller.name, r.len()),
            ),
        }
        self.push_status();
        let (refused, chain) = match &checked {
            Ok(chain) => (Vec::new(), Some(self.chain_info(chain))),
            Err(r) => (refusals(r), None),
        };
        Ok(wire::ConfigureResult { refusals: refused, chain, status: Some(self.status()) })
    }

    fn start(&self, caller: &Caller, request: wire::Start) -> LiveResult<wire::DeviceStatus> {
        self.reap();
        self.arc().start_run(caller, &request)?;
        let what = if request.record { "recording" } else { "a preview" };
        self.log(wire::LogLevel::Info, "device", format!("{} started {what}", caller.name));
        self.push_status();
        Ok(self.status())
    }

    fn stop(&self, caller: &Caller) -> LiveResult<wire::DeviceStatus> {
        self.reap();
        let run = {
            let mut inner = lock(&self.inner);
            Self::require_director(&mut inner, caller)?;
            inner.lifecycle.stop(format!("stopped by {}", caller.name))?;
            inner.run.take()
        };
        if let Some(run) = run {
            *lock(&run.stopped_by) = caller.name.clone();
            run.stop.store(true, Ordering::Relaxed);
            for t in run.threads {
                let _ = t.join();
            }
            lock(&self.inner).last = Some(run.shared.clone());
            // raw.bin → raw.zarr after this answer (FINISHING meanwhile)
            self.finish_files(run.shared);
        }
        self.log(wire::LogLevel::Info, "device", format!("{} stopped the run", caller.name));
        self.push_status();
        Ok(self.status())
    }

    fn set_session(&self, caller: &Caller, request: wire::SetSession) -> LiveResult<wire::DeviceStatus> {
        let settings = request.settings.ok_or_else(|| LiveError::invalid("no settings"))?;
        if !(settings.history_seconds > 0.0 && settings.history_seconds <= 24.0 * 3600.0) {
            return Err(LiveError::invalid("history: between 0 and 24 h"));
        }
        if !matches!(settings.codec.as_str(), "zstd" | "none") {
            return Err(LiveError::invalid(format!("codec {}: zstd or none", settings.codec)));
        }
        if !settings.metadata_json.is_empty()
            && serde_json::from_str::<serde_json::Value>(&settings.metadata_json).is_err()
        {
            return Err(LiveError::invalid("the metadata is not JSON"));
        }
        {
            let mut inner = lock(&self.inner);
            Self::require_director(&mut inner, caller)?;
            if inner.lifecycle.state() != wire::DeviceState::Stopped {
                return Err(LiveError::wrong_state("the session's settings change while stopped"));
            }
            inner.session = settings.clone();
        }
        if let Err(e) = self.save_session(&settings) {
            self.log(wire::LogLevel::Warn, "device", format!("the session's settings were not kept: {e}"));
        }
        self.log(wire::LogLevel::Info, "device", format!("{} changed the session's settings", caller.name));
        self.push_status();
        Ok(self.status())
    }

    fn revisions(&self) -> wire::Revisions {
        wire::Revisions {
            revisions: self
                .revisions()
                .into_iter()
                .map(|r| wire::Revision {
                    num: r.num,
                    rev_id: r.rev_id,
                    parent_rev: r.parent_rev.unwrap_or_default(),
                    effective_sample: r.effective_sample,
                    unix_ns: r.unix_ns,
                    actor: r.actor,
                    change_type: r.change_type,
                    summary: r.summary,
                    diff: r.diff,
                })
                .collect(),
        }
    }

    fn set_parameter(&self, caller: &Caller, request: wire::SetParameter) -> LiveResult<wire::DeviceStatus> {
        let (old_chain, shared) = {
            let mut inner = lock(&self.inner);
            Self::require_director(&mut inner, caller)?;
            let chain = inner.chain.clone().ok_or_else(|| LiveError::wrong_state("no chain is configured"))?;
            (chain, inner.run.as_ref().map(|r| r.shared.clone()))
        };
        let text = with_parameter(&old_chain.spec_json, &request.node, &request.parameter, &request.value_json)
            .map_err(LiveError::invalid)?;
        let chain = self.check_chain(&text).map_err(|r| {
            LiveError::invalid(r.iter().map(|r| format!("{}: {}", r.node, r.reason)).collect::<Vec<_>>().join("; "))
        })?;
        // The shape stays: the same taps, so clients keep their subscriptions
        let shape = |c: &LiveChain| c.taps.iter().map(|t| (t.name.clone(), t.kind, t.channels)).collect::<Vec<_>>();
        if shape(&chain) != shape(&old_chain) {
            return Err(LiveError::invalid("this change alters the chain's taps: configure the new chain (stopped)"));
        }
        let old_value = serde_json::from_str::<serde_json::Value>(&old_chain.spec_json)
            .ok()
            .and_then(|v| v["nodes"][&request.node].get(&request.parameter).cloned());
        let effective_sample = shared.as_ref().map_or(0, |s| lock(&s.run).head_sample);
        let rev = {
            let mut inner = lock(&self.inner);
            inner.chain = Some(chain.clone());
            let old_str = old_value.as_ref().map_or_else(|| "unset".to_string(), |v| v.to_string());
            let summary = format!("{}.{}: {} -> {}", request.node, request.parameter, old_str, request.value_json);
            let diff = vec![
                format!("- {}.{} = {}", request.node, request.parameter, old_str),
                format!("+ {}.{} = {}", request.node, request.parameter, request.value_json),
            ];
            inner.revisions.commit(
                &chain.spec_json,
                effective_sample,
                crate::live::unix_now_ns(),
                &caller.name,
                "set_scalar",
                summary,
                diff,
            )
        };
        self.store_revision(&rev, &chain.spec_json);
        if let Some(shared) = shared {
            *lock(&shared.pending_chain) = Some(chain);
        }
        self.session_log("parameter", json!({"node": request.node, "parameter": request.parameter, "old": old_value, "new": serde_json::from_str::<serde_json::Value>(&request.value_json).ok(), "by": caller.name, "rev_id": rev.rev_id, "effective_sample": rev.effective_sample}));
        self.session_log("revision", json!({"revision": rev}));
        self.log(
            wire::LogLevel::Info,
            "device",
            format!(
                "{} set {}.{} = {} (the chain's filters start again)",
                caller.name, request.node, request.parameter, request.value_json
            ),
        );
        self.push_status();
        Ok(self.status())
    }

    fn request_control(&self, caller: &Caller) -> LiveResult<wire::DeviceStatus> {
        if !caller.may_control {
            return Err(LiveError::new(
                wire::ErrorCode::NoPermission,
                format!("{} may watch only (paired for reading)", caller.name),
            ));
        }
        let outcome = lock(&self.inner).director.request(&caller.name, Instant::now());
        match outcome {
            ControlOutcome::Granted => {
                self.session_log("control", json!({"to": caller.name, "how": "granted"}));
                self.log(wire::LogLevel::Info, "device", format!("{} directs the device", caller.name));
            }
            ControlOutcome::Asked { director } => {
                let _ = self.events.send(wire::DeviceEvent {
                    kind: Some(wire::device_event::Kind::ControlRequested(wire::ControlRequested {
                        by: caller.name.clone(),
                    })),
                });
                self.log(wire::LogLevel::Info, "device", format!("{} asked {director} for control", caller.name));
            }
        }
        self.push_status();
        Ok(self.status())
    }

    fn hand_over(&self, caller: &Caller, to: &str) -> LiveResult<wire::DeviceStatus> {
        {
            let mut inner = lock(&self.inner);
            if !inner.connected.contains_key(to) {
                return Err(LiveError::not_found(format!("{to} is not connected")));
            }
            if !inner.director.hand_over(&caller.name, to, Instant::now()) {
                return Err(LiveError::not_director(inner.director.holder(Instant::now()).unwrap_or("")));
            }
        }
        self.session_log("control", json!({"from": caller.name, "to": to, "how": "handed over"}));
        self.log(wire::LogLevel::Info, "device", format!("{} handed control to {to}", caller.name));
        self.push_status();
        Ok(self.status())
    }

    fn release_control(&self, caller: &Caller) -> LiveResult<wire::DeviceStatus> {
        {
            let mut inner = lock(&self.inner);
            if !inner.director.release(&caller.name, Instant::now()) {
                return Err(LiveError::not_director(inner.director.holder(Instant::now()).unwrap_or("")));
            }
        }
        self.session_log("control", json!({"from": caller.name, "how": "released"}));
        self.push_status();
        Ok(self.status())
    }

    fn mark(&self, caller: &Caller, mut mark: wire::Mark) -> LiveResult<wire::DeviceStatus> {
        let shared = lock(&self.inner)
            .run
            .as_ref()
            .map(|r| r.shared.clone())
            .ok_or_else(|| LiveError::wrong_state("nothing is running to mark"))?;
        if mark.sample == 0 {
            mark.sample = lock(&shared.run).head_sample;
        }
        if let Some(log) = lock(&shared.log).as_mut() {
            let _ = log.log("mark", json!({"sample": mark.sample, "label": mark.label, "by": caller.name}));
        }
        if let Some(store) = &self.store {
            store.marker(crate::live::unix_now_ns(), mark.sample, &mark.label);
        }
        let _ = self.events.send(wire::DeviceEvent { kind: Some(wire::device_event::Kind::Mark(mark)) });
        Ok(self.status())
    }

    fn list_taps(&self) -> Vec<wire::TapInfo> {
        self.taps.taps()
    }

    fn subscribe(&self, _caller: &Caller, request: wire::Subscribe) -> LiveResult<Subscription> {
        self.taps.subscribe(&request)
    }

    fn subscribe_view(&self, _caller: &Caller, request: wire::SubscribeView) -> LiveResult<Subscription> {
        let processor: Option<(Box<dyn ViewProcessor>, usize)> = match &request.processing {
            Some(p) if !p.ops.is_empty() => {
                let info = self
                    .taps
                    .tap(&request.tap)
                    .ok_or_else(|| LiveError::not_found(format!("no tap {}", request.tap)))?;
                let channels: Vec<usize> = if p.channels.is_empty() {
                    (0..info.channels.len()).collect()
                } else {
                    p.channels.iter().map(|&c| c as usize).collect()
                };
                check_channels(&channels, info.channels.len())?;
                let mut runner = self.ops_runner(&p.ops, channels.len(), rate_of(&info))?;
                let rows = runner.chain().taps.first().map_or(channels.len(), |t| t.channels);
                runner.warm().map_err(|e| LiveError::internal(e.to_string()))?;
                Some((Box::new(OpsView { runner, channels }), rows))
            }
            _ => None,
        };
        self.taps.subscribe_view(&request, processor)
    }

    fn read_range(&self, _caller: &Caller, request: wire::ReadRange) -> LiveResult<wire::TapFrame> {
        let info =
            self.taps.tap(&request.tap).ok_or_else(|| LiveError::not_found(format!("no tap {}", request.tap)))?;
        if info.kind != wire::TapKind::Samples as i32 {
            return Err(LiveError::invalid(format!(
                "tap {} carries events: they are in the recording's {}.events.bin",
                request.tap, request.tap
            )));
        }
        let channels: Vec<usize> = if request.channels.is_empty() {
            (0..info.channels.len()).collect()
        } else {
            request.channels.iter().map(|&c| c as usize).collect()
        };
        if channels.len() as u64 * request.count as u64 > MAX_READ_VALUES {
            return Err(LiveError::invalid(format!(
                "at most {MAX_READ_VALUES} values per read: ask for fewer samples or channels"
            )));
        }
        let range = request.first_sample..request.first_sample + request.count as u64;
        // A source's raw tap keeps its stored type (as its frames do); signal taps are float32
        let data = match self.source_index(&request.tap) {
            Some(i) => {
                let shared = self.current_shared().ok_or_else(|| LiveError::wrong_state("no run yet"))?;
                let src = &shared.sources[i];
                check_channels(&channels, src.layout.channel_count())?;
                match src.ring.read_stored(&channels, range.clone()) {
                    Some(bytes) => bytes,
                    None => {
                        let raw = src.raw_path.clone().ok_or_else(|| {
                            LiveError::invalid("a preview keeps only its last seconds (the ring): this range is gone")
                        })?;
                        let rec = dspk::io::ZarrRecording::open(&self.config.data.join(raw))
                            .map_err(|e| LiveError::internal(e.to_string()))?;
                        let mut out = vec![0u8; channels.len() * request.count as usize * src.layout.format.bytes()];
                        rec.read_stored(&channels, range, &mut out).map_err(|e| LiveError::invalid(e.to_string()))?;
                        out
                    }
                }
            }
            None => self.read_tap(&request.tap, &channels, range)?.iter().flat_map(|v| v.to_le_bytes()).collect(),
        };
        Ok(wire::TapFrame {
            tap: 0,
            sequence: 0,
            first_sample: request.first_sample,
            count: request.count,
            source_time_ns: 0,
            sent_unix_ns: crate::live::unix_now_ns(),
            lost_before: 0,
            data,
            keyframe: false,
        })
    }

    fn view(&self, caller: &Caller, request: wire::TapView) -> LiveResult<session::EnvelopeFrame> {
        let view = request.view.ok_or_else(|| LiveError::invalid("a view without its range"))?;
        // The newest view per plot wins: an older one still being made is dropped
        let key = (caller.name.clone(), request.plot_key);
        let generation = {
            let mut views = lock(&self.views);
            let g = views.entry(key.clone()).or_default();
            *g += 1;
            *g
        };
        let superseded = || request.plot_key != 0 && lock(&self.views).get(&key).is_some_and(|&g| g != generation);
        let info =
            self.taps.tap(&request.tap).ok_or_else(|| LiveError::not_found(format!("no tap {}", request.tap)))?;
        let total = info.channels.len();
        let channels: Vec<usize> = if view.channels.is_empty() {
            (0..total).collect()
        } else {
            view.channels.iter().map(|&c| c as usize).collect()
        };
        if view.end <= view.start || view.width == 0 {
            return Err(LiveError::invalid("a view needs start < end and a width"));
        }
        let ops: Vec<String> = view.processing.as_ref().map(|p| p.ops.clone()).unwrap_or_default();
        let rate = rate_of(&info);
        // Zoomed out, unprocessed, a source: from its overview (built as blocks arrived)
        if ops.is_empty()
            && let Some(i) = self.source_index(&request.tap)
            && let Some(shared) = self.current_shared()
            && let Some(min_max) =
                lock(&shared.sources[i].overview).columns(&channels, view.start..view.end, view.width as usize)
        {
            return Ok(session::EnvelopeFrame {
                content: Some(session::envelope_frame::Content::Columns(crate::protocol::wire::Columns {
                    min_max,
                    complete: true,
                })),
            });
        }
        // Zoomed out, unprocessed, a chain's signal tap: from its overview too
        if ops.is_empty()
            && let Some(shared) = self.current_shared()
            && let Some(min_max) = lock(&shared.derived_overview)
                .get(&request.tap)
                .and_then(|o| o.columns(&channels, view.start..view.end, view.width as usize))
        {
            return Ok(session::EnvelopeFrame {
                content: Some(session::envelope_frame::Content::Columns(crate::protocol::wire::Columns {
                    min_max,
                    complete: true,
                })),
            });
        }
        // With viewer ops: the chain runs from a little before the range, so its filters settle
        let warmup = if ops.is_empty() { 0 } else { ((VIEW_WARMUP_SECONDS * rate) as u64).min(view.start) };
        let read_from = view.start - warmup;
        let n = (view.end - read_from) as usize;
        if channels.len() as u64 * n as u64 > MAX_READ_VALUES {
            return Err(LiveError::invalid("this view reads too much at once: zoom in"));
        }
        if superseded() {
            return Err(LiveError::new(wire::ErrorCode::Superseded, "a newer view of this plot came first"));
        }
        let values = self.read_tap(&request.tap, &channels, read_from..view.end)?;
        let (values, rows, first) = if ops.is_empty() {
            (values, channels.len(), read_from)
        } else {
            let mut runner = self.ops_runner(&ops, channels.len(), rate)?;
            let stored: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            let out = runner.process(&stored, n, read_from).map_err(|e| LiveError::internal(e.to_string()))?;
            match out.into_iter().find_map(|o| match o {
                TapOutput::Samples { first_sample, channels, values, .. } => Some((values, channels, first_sample)),
                TapOutput::Events { .. } => None,
            }) {
                Some(v) => v,
                None => return Err(LiveError::invalid("the viewer's ops give no signal for this range")),
            }
        };
        if superseded() {
            return Err(LiveError::new(wire::ErrorCode::Superseded, "a newer view of this plot came first"));
        }
        // The asked range only (the warm-up and any delay cut)
        let len = values.len() / rows.max(1);
        let skip = (view.start.saturating_sub(first) as usize).min(len);
        let keep = ((view.end - view.start) as usize).min(len - skip);
        if keep == 0 {
            return Err(LiveError::invalid("nothing in this range yet"));
        }
        let mut cut = Vec::with_capacity(rows * keep);
        for r in 0..rows {
            cut.extend_from_slice(&values[r * len + skip..r * len + skip + keep]);
        }
        Ok(session::EnvelopeFrame {
            content: Some(session::envelope_frame::Content::Columns(columns(&cut, rows, keep, view.width as usize))),
        })
    }

    fn log(&self, request: wire::GetLog) -> wire::LogEntries {
        let log = lock(&self.log);
        let kept: Vec<wire::LogEntry> = log.iter().filter(|e| e.level >= request.min_level).cloned().collect();
        let skip = if request.entries == 0 { 0 } else { kept.len().saturating_sub(request.entries as usize) };
        wire::LogEntries { entries: kept[skip..].to_vec() }
    }

    fn new_pairing_code(&self, caller: &Caller, control: bool) -> LiveResult<wire::PairingCode> {
        {
            let mut inner = lock(&self.inner);
            Self::require_director(&mut inner, caller)?;
        }
        let authority =
            self.authority.get().ok_or_else(|| LiveError::internal("this device does not pair (no authority)"))?;
        let permission = if control { Permission::Control } else { Permission::Read };
        let code = authority.new_pairing_code(permission).map_err(|e| LiveError::internal(e.to_string()))?;
        self.log(
            wire::LogLevel::Info,
            "device",
            format!("{} made a pairing code ({})", caller.name, if control { "may direct" } else { "watch only" }),
        );
        Ok(wire::PairingCode { code: code.display(), expires_unix: code.expires_unix })
    }

    fn timeline_summary(&self, request: wire::GetTimelineSummary) -> wire::TimelineSummary {
        let bins = lock(&self.timeline_bins);
        let filtered: Vec<&TimelineBinRow> =
            bins.iter().filter(|b| request.device.is_empty() || b.device == request.device).collect();
        let max_bins = request.max_bins as usize;
        if max_bins == 0 || filtered.len() <= max_bins {
            return wire::TimelineSummary { bins: filtered.into_iter().cloned().map(Into::into).collect() };
        }
        let group = filtered.len().div_ceil(max_bins);
        let mut reduced = Vec::with_capacity(max_bins);
        for chunk in filtered.chunks(group) {
            let first = chunk[0];
            let last = chunk[chunk.len() - 1];
            let min_val = chunk.iter().map(|b| b.min_val).fold(f32::INFINITY, f32::min);
            let max_val = chunk.iter().map(|b| b.max_val).fold(f32::NEG_INFINITY, f32::max);
            let rms = (chunk.iter().map(|b| b.rms * b.rms).sum::<f32>() / chunk.len() as f32).sqrt();
            let dropped = chunk.iter().map(|b| b.dropped).sum();
            reduced.push(wire::TimelineBin {
                device: first.device.clone(),
                bin_idx: first.bin_idx,
                start_sample: first.start_sample,
                end_sample: last.end_sample,
                min_val,
                max_val,
                rms,
                dropped,
            });
        }
        wire::TimelineSummary { bins: reduced }
    }

    fn clock_reported(&self, caller: &Caller, offset_ns: i64, round_trip_ns: u64, rate_ppm: f64) {
        {
            let mut logged = lock(&self.clock_logged);
            if logged.get(&caller.name).is_some_and(|t| t.elapsed() < CLOCK_LOG_EVERY) {
                return;
            }
            logged.insert(caller.name.clone(), Instant::now());
        }
        // The client's comparison: device minus client clock, and how much faster the device's
        // runs; kept with the run, so recordings of several devices line up
        if let Some(store) = &self.store {
            store.clock(crate::live::unix_now_ns(), &caller.name, offset_ns, round_trip_ns, rate_ppm);
        }
        self.session_log(
            "clock",
            json!({"client": caller.name, "offset_ns": offset_ns, "round_trip_ns": round_trip_ns, "rate_ppm": rate_ppm}),
        );
    }
}

/// Free space (bytes) where `dir` is; 0 when it cannot be read.
fn disk_free(dir: &std::path::Path) -> u64 {
    #[cfg(unix)]
    {
        let probe = dir.ancestors().find(|p| p.exists()).unwrap_or(dir);
        rustix::fs::statvfs(probe).map(|s| s.f_bavail.saturating_mul(s.f_frsize)).unwrap_or(0)
    }
    #[cfg(not(unix))]
    {
        let _ = dir;
        0
    }
}
