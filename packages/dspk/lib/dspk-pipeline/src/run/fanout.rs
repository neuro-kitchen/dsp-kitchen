use super::*;

/// How many stages every branch starts with in common: the same nodes of the spec (so the same
/// stages), counted from the read.
pub(super) fn shared_stages(prepared: &[Prepared]) -> usize {
    let Some(first) = prepared.first() else { return 0 };
    let mut n = 0;
    while n < first.stages.len()
        && prepared.iter().all(|p| p.stages.get(n).is_some_and(|(id, _)| *id == first.stages[n].0))
    {
        n += 1;
    }
    n
}

/// The branches of a branched spec (each prepared as its own chain), from one read of the
/// recording: each window is read once and goes through every branch's device workspace to its
/// own writer. All branches run in window mode with the largest halo of any (or all in stream
/// mode when every branch can); resampling branches are not supported here.
pub(super) fn execute_fanout(
    specs: &[PipelineSpec],
    prepared: Vec<Prepared>,
    mut observe: impl FnMut(usize, usize, DataMovement) -> bool,
) -> Result<Vec<RunReport>, PipelineError> {
    let started = Instant::now();
    // Whitening stages fitted first, on the device the branches run on
    let fit_target = match &specs[0].execution.runtime {
        Some(name) => ComputeTarget::parse(name).and_then(ComputeTarget::checked),
        None => ComputeTarget::from_env(),
    }
    .map_err(|e| PipelineError::Compute(e.to_string()))?;
    let mut prepared = prepared;
    for p in &mut prepared {
        p.fit(fit_target)?;
    }
    let invalid = |m: &str| Err(PipelineError::Invalid(m.to_string()));
    let first = &prepared[0];
    if prepared.iter().any(|p| {
        p.channels != first.channels
            || p.range != first.range
            || p.stored_upload != first.stored_upload
            || p.stored_format != first.stored_format
    }) {
        return invalid("the branches of one spec read the same recording the same way (channels, range, upload)");
    }
    if prepared.iter().any(|p| p.resample.is_some()) {
        return invalid("resample in a branched spec: write that branch with its own spec");
    }
    if prepared.iter().any(|p| p.script.is_some()) {
        return invalid("a script in a branched spec: write that branch with its own spec");
    }
    if prepared.iter().any(|p| p.crossings.is_some()) {
        return invalid("crossings in a branched spec: write those events with their own spec");
    }
    // One schedule for all: stream when every branch streams, else windows with the largest halo
    let stream = prepared.iter().all(|p| p.mode == ExecutedMode::Stream);
    let mut halo = (0usize, 0usize);
    if !stream {
        for p in &prepared {
            let (l, r) = match p.mode {
                ExecutedMode::Windows { left, right } => (left, right),
                ExecutedMode::Stream => {
                    p.pipeline.settling(p.sample_rate).map_err(|e| PipelineError::Invalid(e.to_string()))?
                }
            };
            halo = (halo.0.max(l), halo.1.max(r));
        }
    }
    let mode = if stream { ExecutedMode::Stream } else { ExecutedMode::Windows { left: halo.0, right: halo.1 } };
    let (channels, range, stored_upload, stored_format) =
        (first.channels.clone(), first.range.clone(), first.stored_upload, first.stored_format);
    let info = first.source.info();
    let nch = channels.len();
    let schedule = dspk_ops::base::ChunkSchedule::new(
        range.clone(),
        specs[0].execution.chunk_samples.max(1) as u64,
        halo.0 as u64,
        halo.1 as u64,
        info.samples,
    );
    let target = match &specs[0].execution.runtime {
        Some(name) => ComputeTarget::parse(name).and_then(ComputeTarget::checked),
        None => ComputeTarget::from_env(),
    }
    .map_err(|e| PipelineError::Compute(e.to_string()))?;
    let capacity = schedule.max_read_samples().max(1);
    // A workspace for `pipeline`; `takes_input`: it receives the read windows (the stored values'
    // scaling is its job), else the device output of the shared stages
    let make = |pipeline: StageChain, takes_input: bool| -> Result<ChainWorkspace<f32>, PipelineError> {
        let client = target.client().map_err(|e| PipelineError::Compute(e.to_string()))?;
        let mut ws = if stream {
            ChainWorkspace::<f32>::new_stateful(client, pipeline, nch, capacity, first.sample_rate)
        } else {
            ChainWorkspace::<f32>::new(client, pipeline, nch, capacity, first.sample_rate)
        }
        .map_err(|e| PipelineError::Invalid(e.to_string()))?;
        if stored_upload && takes_input {
            let gains: Vec<f32> = channels.iter().map(|&c| info.channels[c].gain).collect();
            let offsets: Vec<f32> = channels.iter().map(|&c| info.channels[c].offset).collect();
            ws.set_stored_scaling(&gains, &offsets);
        }
        Ok(ws)
    };
    // The stages every branch starts with (the same nodes of the spec) run once per window; each
    // branch then runs only its own stages, on the shared result in device memory
    let shared = shared_stages(&prepared);
    let mut prefix = match shared {
        0 => None,
        n => Some(make(StageChain::with_stages(first.stages[..n].iter().map(|(_, s)| s.clone()).collect()), true)?),
    };
    let mut workspaces = Vec::with_capacity(prepared.len());
    let mut sinks = Vec::with_capacity(prepared.len());
    for p in &prepared {
        let pipeline = if shared > 0 {
            StageChain::with_stages(p.stages[shared..].iter().map(|(_, s)| s.clone()).collect())
        } else {
            p.pipeline.clone()
        };
        workspaces.push(make(pipeline, prefix.is_none())?);
        if let Some(dir) = p.output.parent().filter(|d| !d.as_os_str().is_empty()) {
            std::fs::create_dir_all(dir).map_err(|e| PipelineError::Io(format!("{}: {e}", dir.display())))?;
        }
        sinks.push(match p.format {
            OutputFormat::Raw => {
                let file =
                    File::create(&p.output).map_err(|e| PipelineError::Io(format!("{}: {e}", p.output.display())))?;
                Sink::Raw { file: BufWriter::new(file), frames: Vec::new(), parallel: p.zarr.parallel }
            }
            OutputFormat::Zarr => {
                let mut w = ZarrWriter::create(&p.output, p.names.len(), p.out_samples, p.out_rate, &p.unit, &p.zarr)?;
                w.set_channel_names(&p.names)?;
                Sink::Zarr(w)
            }
            OutputFormat::Events => unreachable!("branched specs refuse crossings"),
        });
    }

    let keep_rows: Vec<Option<Handle>> = prepared
        .iter()
        .zip(&workspaces)
        .map(|(p, ws)| {
            p.keep.as_ref().map(|k| buffer::upload(ws.client(), &k.iter().map(|&c| c as u32).collect::<Vec<u32>>()))
        })
        .collect();
    let mut bytes = DataMovement::default();
    let mut timings = StageTimings::default();
    let loader = WindowLoader::with_channels(first.source.as_ref(), channels.clone());
    let total_windows = schedule.len();
    let mut done = 0;
    let mut cancelled = false;
    let (sent, written) = std::thread::scope(|scope| {
        let mut queues = Vec::new();
        let mut writers = Vec::new();
        for (sink, p) in sinks.into_iter().zip(&prepared) {
            let (queue, blocks) = sync_channel::<Block>(WRITE_QUEUE_WINDOWS);
            queues.push(queue);
            let out_nch = p.names.len();
            writers.push(scope.spawn(move || sink.drain(blocks, out_nch)));
        }
        let mut idle = Instant::now();
        let mut each = |win: &HaloWindow,
                        input: Input<'_>,
                        bytes: &mut DataMovement,
                        timings: &mut StageTimings|
         -> DspResult<bool> {
            let t = Instant::now();
            timings.read_wait += (t - idle).as_secs_f64();
            bytes.read += (nch * win.read_len() * stored_format.bytes()) as u64;
            let n = win.read_len();
            let last = workspaces.len() - 1;
            let mut owned = match &input {
                Input::Stored(v) => Some(v.clone()),
                Input::Values(_) => None,
            };
            // The shared stages, once: their result stays on the device for every branch
            let shared_out = match prefix.as_mut() {
                Some(pw) => Some(match &input {
                    Input::Stored(_) => {
                        let stored = owned.take().unwrap_or_default();
                        bytes.uploaded += stored_word_bytes(stored.len()) as u64;
                        pw.process_owned_stored_chunk_in_vram(stored, stored_format, n)?
                    }
                    Input::Values(samples) => {
                        bytes.uploaded += (samples.len() * 4) as u64;
                        pw.process_chunk_in_vram(samples, n)
                    }
                }),
                None => None,
            };
            for (i, ws) in workspaces.iter_mut().enumerate() {
                let handle = if let Some(shared) = &shared_out {
                    ws.process_handle(shared, n)
                } else {
                    match &input {
                        Input::Stored(_) => {
                            // Each branch takes the stored values (the last one takes them as they are)
                            let stored = if i == last {
                                owned.take().unwrap_or_default()
                            } else {
                                owned.clone().unwrap_or_default()
                            };
                            bytes.uploaded += stored_word_bytes(stored.len()) as u64;
                            ws.process_owned_stored_chunk_in_vram(stored, stored_format, n)?
                        }
                        Input::Values(samples) => {
                            bytes.uploaded += (samples.len() * 4) as u64;
                            ws.process_chunk_in_vram(samples, n)
                        }
                    }
                };
                // A branch that writes fewer channels gathers them on the device first
                let out_nch = prepared[i].names.len();
                let handle = match &keep_rows[i] {
                    Some(rows) => {
                        let kept = buffer::empty::<f32>(ws.client(), out_nch * n);
                        execute_gather_rows::<f32>(ws.client(), &handle, rows, &kept, nch, out_nch, n);
                        kept
                    }
                    None => handle,
                };
                let rows = buffer::download_prefix::<f32>(ws.client(), handle, out_nch * n);
                bytes.downloaded += (rows.len() * 4) as u64;
                bytes.written += (win.valid_local.len() * out_nch * 4) as u64;
                let waited = Instant::now();
                queues[i]
                    .send(Block { rows, row_len: n, cols: win.valid_local.clone() })
                    .map_err(|_| writer_stopped())?;
                timings.write_wait += waited.elapsed().as_secs_f64();
            }
            timings.device += t.elapsed().as_secs_f64();
            done += 1;
            cancelled = !observe(done, total_windows, *bytes);
            idle = Instant::now();
            Ok(!cancelled)
        };
        let streamed = if stored_upload {
            loader.stream_stored_owned_while(schedule.windows(), |win, stored| {
                each(win, Input::Stored(stored), &mut bytes, &mut timings)
            })
        } else {
            loader.stream_while(schedule.windows(), |win, samples| {
                each(win, Input::Values(samples), &mut bytes, &mut timings)
            })
        };
        drop(queues);
        let mut written = Vec::new();
        for w in writers {
            written.push(w.join().unwrap_or_else(|_| Err(DspError::Io("the output writer panicked".into()))));
        }
        (streamed, written)
    });
    let cleanup = || {
        for p in &prepared {
            match p.format {
                OutputFormat::Raw => drop(std::fs::remove_file(&p.output)),
                OutputFormat::Zarr => drop(std::fs::remove_dir_all(&p.output)),
                OutputFormat::Events => {}
            }
        }
    };
    if cancelled {
        cleanup();
        return Err(PipelineError::Cancelled);
    }
    let mut stats = Vec::new();
    for w in written {
        match w {
            Ok(s) => stats.push(s),
            Err(e) => {
                cleanup();
                return Err(e.into());
            }
        }
    }
    if let Err(e) = sent {
        cleanup();
        return Err(e.into());
    }
    timings.encode = stats.iter().map(|s| s.encode.as_secs_f64()).sum();
    timings.disk = stats.iter().map(|s| s.disk.as_secs_f64()).sum();
    let mut reports = Vec::new();
    for (p, one) in prepared.iter().zip(specs) {
        if p.format == OutputFormat::Raw {
            let mut params = RawParams::new(p.names.len(), p.out_rate, SampleFormat::F32, MemoryOrder::TimeMajor);
            params.unit = p.unit.clone();
            params.samples = Some(p.out_samples);
            params.write_sidecar(&p.output)?;
        }
        let provenance = provenance_path(&p.output);
        std::fs::write(&provenance, one.to_json())
            .map_err(|e| PipelineError::Io(format!("{}: {e}", provenance.display())))?;
        reports.push(RunReport {
            mode,
            runtime: target.name(),
            stored_upload,
            channels: p.names.len(),
            samples: p.out_samples,
            sample_rate_hz: p.out_rate,
            windows: schedule.len(),
            bytes,
            output: p.output.clone(),
            provenance,
            seconds: started.elapsed().as_secs_f64(),
            timings,
        });
    }
    Ok(reports)
}

/// A window as read: stored values (bytes) or scaled values.
pub(super) enum Input<'a> {
    Stored(Vec<u8>),
    Values(&'a [f32]),
}

/// A script's processed window (`channels` rows of its own samples) as a block for the writer.
#[cfg(not(target_family = "wasm"))]
pub(super) fn script_block(rows: Vec<Vec<f32>>) -> Block {
    let row_len = rows.first().map_or(0, Vec::len);
    Block { rows: rows.concat(), row_len, cols: 0..row_len }
}

pub(super) fn writer_stopped() -> DspError {
    DspError::Io("the output writer stopped".into())
}

/// Columns `cols` of a processed `[channels, row_len]` window, for the writer.
pub(super) struct Block {
    pub(super) rows: Vec<f32>,
    pub(super) row_len: usize,
    pub(super) cols: std::ops::Range<usize>,
}

/// Where the writer thread puts blocks.
pub(super) enum Sink {
    /// Raw float32, time-major (frames of all channels, sample after sample).
    Raw {
        file: BufWriter<File>,
        frames: Vec<u8>,
        parallel: bool,
    },
    Zarr(ZarrWriter),
}

/// Time the writer thread spent on its two steps.
#[derive(Default)]
pub(super) struct WriterStats {
    pub(super) encode: Duration,
    pub(super) disk: Duration,
}

impl Sink {
    /// Writes every block from `blocks` until the sender hangs up, then completes the file.
    pub(super) fn drain(mut self, blocks: Receiver<Block>, nch: usize) -> DspResult<WriterStats> {
        let mut stats = WriterStats::default();
        for Block { rows, row_len, cols } in blocks {
            match &mut self {
                Sink::Raw { file, frames, parallel } => {
                    // Frames (all channels of one sample), blocks of samples per task: in
                    // parallel by default
                    use rayon::prelude::*;
                    let clock = Instant::now();
                    let frame = nch * size_of::<f32>();
                    frames.resize(cols.len() * frame, 0);
                    let first = cols.start;
                    let encode = |(block, out): (usize, &mut [u8])| {
                        for (j, f) in out.chunks_exact_mut(frame).enumerate() {
                            let t = first + block * ENCODE_SAMPLES_PER_TASK + j;
                            for (c, v) in f.chunks_exact_mut(size_of::<f32>()).enumerate() {
                                v.copy_from_slice(&rows[c * row_len + t].to_le_bytes());
                            }
                        }
                    };
                    if *parallel {
                        frames.par_chunks_mut(frame * ENCODE_SAMPLES_PER_TASK).enumerate().for_each(encode);
                    } else {
                        frames.chunks_mut(frame * ENCODE_SAMPLES_PER_TASK).enumerate().for_each(encode);
                    }
                    stats.encode += clock.elapsed();
                    let clock = Instant::now();
                    file.write_all(frames)?;
                    stats.disk += clock.elapsed();
                }
                // Copying into chunk buffers is cheap next to compressing and storing them (in
                // parallel, inside `push`): counted as disk
                Sink::Zarr(writer) => {
                    let clock = Instant::now();
                    writer.push(&rows, row_len, cols)?;
                    stats.disk += clock.elapsed();
                }
            }
        }
        let clock = Instant::now();
        match self {
            Sink::Raw { mut file, .. } => file.flush()?,
            Sink::Zarr(writer) => writer.finish()?,
        }
        stats.disk += clock.elapsed();
        Ok(stats)
    }
}
