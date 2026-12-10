//! The executor: a recording through the chain's stages on the device, window by window, into the
//! output file.
//!
//! Every window crosses to the device once and back once ([`ChainWorkspace`]: filters designed
//! and uploaded once, device buffers reused). Integer recordings cross as their stored integers and
//! are scaled on the device. Three threads overlap: the next window is read while the current one
//! runs ([`WindowLoader`]), and a writer thread takes downloaded windows through a bounded queue
//! ([`WRITE_QUEUE_WINDOWS`]) and writes them: raw float32 time-major, or Zarr chunks directly
//! ([`ZarrWriter`]). [`DataMovement`] counts the bytes of each step, [`StageTimings`] the time.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, sync_channel};
use std::time::Duration;
use web_time::Instant;

use cubecl::prelude::Client;
use cubecl::server::Handle;
use dspk::io::{RawParams, ZarrWriter};
use dspk_ops::base::{
    ComputeTarget, DspError, DspResult, HaloWindow, MemoryOrder, RecordingSource, SampleFormat, WindowLoader,
};
use dspk_ops::core::buffer;
use dspk_ops::core::layout::execute_gather_rows;
use dspk_ops::math::stored_word_bytes;
use dspk_ops::resampler::{execute_resample_poly, resample_poly_len};
use dspk_ops::stages::{ChainWorkspace, StageChain};

use crate::PipelineError;
use crate::prepare::{ExecutedMode, Prepared, default_open, prepare};
use crate::spec::{OutputFormat, PipelineSpec};

mod events;
mod fanout;

use events::execute_events;
pub use events::{EVENTS_VERSION, events_csv, events_frame, write_events};
#[cfg(not(target_family = "wasm"))]
pub use events::{read_events_zarr, write_events_zarr};
#[cfg(not(target_family = "wasm"))]
use fanout::script_block;
use fanout::{Block, Sink, execute_fanout, writer_stopped};
/// Appended to the output path for the canonical spec written next to it (provenance).
pub const PROVENANCE_SUFFIX: &str = ".pipeline.json";

/// Appended to the output path for the record of the run that wrote it (`<out>.run.json`): when it
/// ran, what ran it, the inputs as they were (size, modified time: changed since?), what was
/// written and how long it took. The spec beside it (`.pipeline.json`) stays the re-runnable part.
pub const RUN_SUFFIX: &str = ".run.json";

/// Version of the run record (`dspk_run`).
pub const RUN_RECORD_VERSION: u32 = 1;

/// Samples per parallel task when raw output frames are built.
const ENCODE_SAMPLES_PER_TASK: usize = 4096;

/// Downloaded windows waiting for the writer thread, at most: enough to absorb a slow write, and
/// a bound on the memory they hold (each is `channels × window` float32 values).
pub const WRITE_QUEUE_WINDOWS: usize = 2;

/// Bytes moved by a run, step by step (window halos included: they are read, uploaded and
/// downloaded with their window).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DataMovement {
    /// Stored bytes read from the input recording.
    pub read: u64,
    /// Bytes uploaded to the device.
    pub uploaded: u64,
    /// Bytes downloaded from the device.
    pub downloaded: u64,
    /// Bytes written to the output (float32).
    pub written: u64,
}

/// Where a run spent its time, in seconds. Reading, the device and the writer run on three
/// threads at once, so these add up to more than [`RunReport::seconds`]; the largest of
/// `read_wait`, `device` and `encode + disk` is the bottleneck.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct StageTimings {
    /// Device thread waiting for the next window from the reader (read-ahead thread): reading is
    /// the bottleneck when this is large.
    pub read_wait: f64,
    /// Upload, every stage, resampling and download, on the device thread.
    pub device: f64,
    /// Device thread waiting for room in the writer's queue: writing is the bottleneck when this is
    /// large.
    pub write_wait: f64,
    /// Writer thread: channel-major windows into the output layout (raw: time-major frames;
    /// Zarr: chunk buffers).
    pub encode: f64,
    /// Writer thread: handing bytes to the file system (raw writes, Zarr chunk stores).
    pub disk: f64,
    /// Device thread: a `script` node's function on every window (out of process).
    pub script: f64,
}

/// What a run did.
#[derive(Debug, Clone)]
pub struct RunReport {
    pub mode: ExecutedMode,
    pub runtime: &'static str,
    /// `true` when stored integers were uploaded and scaled on the device.
    pub stored_upload: bool,
    pub channels: usize,
    /// Samples per channel written (`stop - start`, resampled when the chain ends with `resample`).
    pub samples: u64,
    pub sample_rate_hz: f64,
    pub windows: usize,
    pub bytes: DataMovement,
    pub output: PathBuf,
    /// The canonical spec written next to the output.
    pub provenance: PathBuf,
    pub seconds: f64,
    pub timings: StageTimings,
}

/// Where a run is, passed to the observer after each window.
#[derive(Debug, Clone, Copy)]
pub struct Progress {
    /// Input being processed (0-based) and the number of inputs.
    pub input: usize,
    pub inputs: usize,
    /// Windows of this input done, and its total.
    pub windows_done: usize,
    pub windows: usize,
    pub bytes: DataMovement,
}

/// Runs `spec` once per input, resolving relative paths against `base_dir`, opening recordings
/// with `dspk::io::open` (generic formats). One report per input, in order.
pub fn run(spec: &PipelineSpec, base_dir: &Path) -> Result<Vec<RunReport>, PipelineError> {
    run_with(spec, base_dir, default_open, |_| true)
}

/// [`run`] with recordings opened by `open` (e.g. a crate that adds formats, such as
/// `dspk_synapse::io`) and `observe` called after each window: returning `false` cancels the run
/// ([`PipelineError::Cancelled`]; the unfinished output is removed, finished inputs stay).
pub fn run_with(
    spec: &PipelineSpec,
    base_dir: &Path,
    open: impl Fn(&Path, Option<&str>) -> DspResult<Box<dyn RecordingSource>>,
    mut observe: impl FnMut(&Progress) -> bool,
) -> Result<Vec<RunReport>, PipelineError> {
    if spec.writes() > 1 {
        // A branched spec: every branch from one read of the recording
        let mut ones = Vec::new();
        let mut prepared = Vec::new();
        for branch in spec.branches()? {
            let mut expanded = branch.expand_inputs(base_dir)?;
            if expanded.len() != 1 {
                return Err(PipelineError::Invalid(
                    "a branched spec reads one recording (no globs or input lists)".into(),
                ));
            }
            let one = expanded.remove(0);
            prepared.push(prepare(&one, base_dir, &open)?);
            ones.push(one);
        }
        let started_at = dspk_ops::base::time::wall::now_rfc3339();
        let paths: Vec<Vec<PathBuf>> = prepared.iter().map(|p| p.input_paths.clone()).collect();
        let reports = execute_fanout(&ones, prepared, |windows_done, windows, bytes| {
            observe(&Progress { input: 0, inputs: 1, windows_done, windows, bytes })
        })?;
        for (report, inputs) in reports.iter().zip(&paths) {
            write_run_record(report, inputs, &started_at)?;
        }
        return Ok(reports);
    }
    let specs = spec.expand_inputs(base_dir)?;
    let inputs = specs.len();
    let mut reports = Vec::with_capacity(inputs);
    for (input, one) in specs.iter().enumerate() {
        let started_at = dspk_ops::base::time::wall::now_rfc3339();
        let prepared = prepare(one, base_dir, &open)?;
        let paths = prepared.input_paths.clone();
        let report = execute(one, prepared, |windows_done, windows, bytes| {
            observe(&Progress { input, inputs, windows_done, windows, bytes })
        })?;
        write_run_record(&report, &paths, &started_at)?;
        reports.push(report);
    }
    Ok(reports)
}

/// Writes `<output>.run.json` for `report` (see [`RUN_SUFFIX`]).
fn write_run_record(report: &RunReport, inputs: &[PathBuf], started_at: &str) -> Result<(), PipelineError> {
    use dspk_ops::base::time::wall::{file_time_rfc3339, now_rfc3339};
    let inputs: Vec<serde_json::Value> = inputs
        .iter()
        .map(|p| {
            let meta = std::fs::metadata(p).ok();
            serde_json::json!({
                "path": p.display().to_string(),
                "bytes": meta.as_ref().filter(|m| m.is_file()).map(|m| m.len()),
                "modified": meta.and_then(|m| file_time_rfc3339(m.modified())),
            })
        })
        .collect();
    let file = |p: &Path| p.file_name().map(|n| n.to_string_lossy().into_owned());
    let (b, t) = (&report.bytes, &report.timings);
    let record = serde_json::json!({
        "dspk_run": RUN_RECORD_VERSION,
        "written_by": concat!("dspk-pipeline ", env!("CARGO_PKG_VERSION")),
        "started_at": started_at,
        "ended_at": now_rfc3339(),
        "seconds": report.seconds,
        "runtime": report.runtime,
        "mode": format!("{:?}", report.mode),
        "stored_upload": report.stored_upload,
        "inputs": inputs,
        "output": file(&report.output),
        "spec": file(&report.provenance),
        "channels": report.channels,
        "samples": report.samples,
        "sample_rate_hz": report.sample_rate_hz,
        "windows": report.windows,
        "bytes": { "read": b.read, "uploaded": b.uploaded, "downloaded": b.downloaded, "written": b.written },
        "timings_s": { "read_wait": t.read_wait, "device": t.device, "write_wait": t.write_wait, "encode": t.encode, "disk": t.disk, "script": t.script },
    });
    let path = run_record_path(&report.output);
    let text = serde_json::to_string_pretty(&record).map_err(|e| PipelineError::Io(e.to_string()))?;
    std::fs::write(&path, text).map_err(|e| PipelineError::Io(format!("{}: {e}", path.display())))
}

/// `<output>.run.json`.
pub fn run_record_path(output: &Path) -> PathBuf {
    let mut name = output.as_os_str().to_owned();
    name.push(RUN_SUFFIX);
    PathBuf::from(name)
}

/// Runs one prepared input on the device.
fn execute(
    spec: &PipelineSpec,
    p: Prepared,
    mut observe: impl FnMut(usize, usize, DataMovement) -> bool,
) -> Result<RunReport, PipelineError> {
    let started = Instant::now();
    let target = match &spec.execution.runtime {
        Some(name) => ComputeTarget::parse(name).and_then(ComputeTarget::checked),
        None => ComputeTarget::from_env(),
    }
    .map_err(|e| PipelineError::Compute(e.to_string()))?;
    let mut p = p;
    p.fit(target)?;
    if p.crossings.is_some() {
        return execute_events(spec, p, target, started, observe);
    }
    let Prepared {
        source,
        pipeline,
        resample,
        channels,
        range,
        unit,
        sample_rate,
        stored_format,
        stored_upload,
        mode,
        schedule,
        out_rate,
        out_samples,
        output,
        format,
        zarr,
        names,
        keep,
        script,
        ..
    } = p;
    let info = source.info();
    let nch = channels.len();
    // Channels written: the kept ones, gathered on the device before the download
    let out_nch = names.len();
    let client = target.client().map_err(|e| PipelineError::Compute(e.to_string()))?;
    let capacity = schedule.max_read_samples().max(1);
    let mut workspace = match mode {
        ExecutedMode::Stream => ChainWorkspace::<f32>::new_stateful(client, pipeline, nch, capacity, sample_rate),
        ExecutedMode::Windows { .. } => ChainWorkspace::<f32>::new(client, pipeline, nch, capacity, sample_rate),
    }
    .map_err(|e| PipelineError::Invalid(e.to_string()))?;
    if stored_upload {
        let gains: Vec<f32> = channels.iter().map(|&c| info.channels[c].gain).collect();
        let offsets: Vec<f32> = channels.iter().map(|&c| info.channels[c].offset).collect();
        workspace.set_stored_scaling(&gains, &offsets);
    }

    if let Some(dir) = output.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir).map_err(|e| PipelineError::Io(format!("{}: {e}", dir.display())))?;
    }
    let sink = match format {
        OutputFormat::Raw => {
            let file = File::create(&output).map_err(|e| PipelineError::Io(format!("{}: {e}", output.display())))?;
            Sink::Raw { file: BufWriter::new(file), frames: Vec::new(), parallel: zarr.parallel }
        }
        OutputFormat::Zarr => {
            let mut w = ZarrWriter::create(&output, out_nch, out_samples, out_rate, &unit, &zarr)?;
            w.set_channel_names(&names)?;
            Sink::Zarr(w)
        }
        OutputFormat::Events => unreachable!("an events chain runs in execute_events"),
    };

    // A script node: its function on every processed window, before the writer
    #[cfg(target_family = "wasm")]
    if script.is_some() {
        return Err(PipelineError::Invalid("a script node runs on a computer, not in a browser".into()));
    }
    #[cfg(not(target_family = "wasm"))]
    let mut script = match &script {
        Some((path, params)) => {
            let window = schedule.windows().iter().map(|w| (w.valid_global.end - w.valid_global.start) as usize).max();
            Some(crate::script::ScriptStage::new(path, params, out_nch, out_rate, window.unwrap_or(0))?)
        }
        None => None,
    };

    let mut bytes = DataMovement::default();
    let mut timings = StageTimings::default();
    let loader = WindowLoader::with_channels(source.as_ref(), channels.clone());
    let total_windows = schedule.len();
    let mut done = 0;
    let mut cancelled = false;
    let read_bytes = |win: &HaloWindow| (nch * win.read_len() * stored_format.bytes()) as u64;
    let origin = range.start;

    let (sent, written) = std::thread::scope(|scope| {
        let (queue, windows) = sync_channel::<Block>(WRITE_QUEUE_WINDOWS);
        let writer = scope.spawn(move || sink.drain(windows, out_nch));
        // Owns the queue: dropping it tells the writer no more blocks come
        let send = move |block: Block, timings: &mut StageTimings| -> DspResult<()> {
            let waited = Instant::now();
            // The writer only hangs up after an error, which the join below reports
            queue.send(block).map_err(|_| writer_stopped())?;
            timings.write_wait += waited.elapsed().as_secs_f64();
            Ok(())
        };
        // Through the script node, when there is one: it gives each window once the next one's
        // head is known (its context), so it is one window behind
        #[cfg(not(target_family = "wasm"))]
        let script = &mut script;
        // `mut` for the script stage it borrows (none in a browser)
        #[cfg_attr(target_family = "wasm", allow(unused_mut))]
        let mut forward = |block: Block, timings: &mut StageTimings| -> DspResult<()> {
            #[cfg(not(target_family = "wasm"))]
            if let Some(s) = script.as_mut() {
                let rows = (0..out_nch)
                    .map(|c| {
                        block.rows[c * block.row_len + block.cols.start..c * block.row_len + block.cols.end].to_vec()
                    })
                    .collect();
                let started = Instant::now();
                let out = s.push(rows).map_err(|e| DspError::InvalidConfig(e.to_string()))?;
                timings.script += started.elapsed().as_secs_f64();
                return match out {
                    Some(rows) => send(script_block(rows), timings),
                    None => Ok(()),
                };
            }
            send(block, timings)
        };
        // Downloads a processed window (resampled on the device first, when the chain ends with
        // one) and queues the samples it owns for the writer
        let keep_rows = keep
            .as_ref()
            .map(|k| buffer::upload(workspace.client(), &k.iter().map(|&c| c as u32).collect::<Vec<u32>>()));
        let finish = |win: &HaloWindow, handle: Handle, client: &Client, bytes: &mut DataMovement| -> Block {
            let n = win.read_len();
            let handle = match &keep_rows {
                Some(rows) => {
                    let kept = buffer::empty::<f32>(client, out_nch * n);
                    execute_gather_rows::<f32>(client, &handle, rows, &kept, nch, out_nch, n);
                    kept
                }
                None => handle,
            };
            let nch = out_nch;
            let block = match &resample {
                None => Block {
                    rows: buffer::download_prefix::<f32>(client, handle, nch * n),
                    row_len: n,
                    cols: win.valid_local.clone(),
                },
                Some(r) => {
                    let out_len = resample_poly_len(n, r.up, r.down);
                    let out = buffer::empty::<f32>(client, nch * out_len);
                    execute_resample_poly::<f32>(client, &handle, &out, nch, n, r.up, r.down, &r.filter, r.edge);
                    // Output j of the window is input `read_start + j · down / up`
                    let first = ((win.valid_global.start - win.read_global.start) as usize) * r.up / r.down;
                    let to_end = resample_poly_len((win.valid_global.end - origin) as usize, r.up, r.down);
                    let start = ((win.valid_global.start - origin) as usize) * r.up / r.down;
                    let count = to_end - start;
                    Block {
                        rows: buffer::download_prefix::<f32>(client, out, nch * out_len),
                        row_len: out_len,
                        cols: first..(first + count).min(out_len),
                    }
                }
            };
            bytes.downloaded += (block.rows.len() * 4) as u64;
            bytes.written += (block.cols.len() * nch * 4) as u64;
            block
        };
        let mut idle = Instant::now();
        let streamed = if stored_upload {
            loader.stream_stored_owned_while(schedule.windows(), |win, stored| {
                let started = Instant::now();
                timings.read_wait += (started - idle).as_secs_f64();
                bytes.read += read_bytes(win);
                bytes.uploaded += stored_word_bytes(stored.len()) as u64;
                let handle = workspace.process_owned_stored_chunk_in_vram(stored, stored_format, win.read_len())?;
                let block = finish(win, handle, workspace.client(), &mut bytes);
                timings.device += started.elapsed().as_secs_f64();
                forward(block, &mut timings)?;
                done += 1;
                cancelled = !observe(done, total_windows, bytes);
                idle = Instant::now();
                Ok(!cancelled)
            })
        } else {
            loader.stream_while(schedule.windows(), |win, samples| {
                let started = Instant::now();
                timings.read_wait += (started - idle).as_secs_f64();
                bytes.read += read_bytes(win);
                bytes.uploaded += (samples.len() * 4) as u64;
                let handle = workspace.process_chunk_in_vram(samples, win.read_len());
                let block = finish(win, handle, workspace.client(), &mut bytes);
                timings.device += started.elapsed().as_secs_f64();
                forward(block, &mut timings)?;
                done += 1;
                cancelled = !observe(done, total_windows, bytes);
                idle = Instant::now();
                Ok(!cancelled)
            })
        };
        #[cfg(not(target_family = "wasm"))]
        drop(forward);
        // The script's last window (no context after it)
        #[cfg(not(target_family = "wasm"))]
        let streamed = streamed.and_then(|()| match script.as_mut().filter(|_| !cancelled) {
            Some(s) => {
                let started = Instant::now();
                let last = s.finish().map_err(|e| DspError::InvalidConfig(e.to_string()))?;
                timings.script += started.elapsed().as_secs_f64();
                last.map_or(Ok(()), |rows| send(script_block(rows), &mut timings))
            }
            None => Ok(()),
        });
        drop(send);
        // The writer's own error explains a failed send; report it first
        let written = writer.join().unwrap_or_else(|_| Err(DspError::Io("the output writer panicked".into())));
        (streamed, written)
    });
    let cleanup = || match format {
        OutputFormat::Raw => drop(std::fs::remove_file(&output)),
        OutputFormat::Zarr => drop(std::fs::remove_dir_all(&output)),
        OutputFormat::Events => {}
    };
    // A cancelled run leaves the output incomplete (a Zarr writer then reports missing samples)
    if cancelled {
        cleanup();
        return Err(PipelineError::Cancelled);
    }
    let stats = match (sent, written) {
        (Ok(()), Ok(stats)) => stats,
        // A failed send is explained by the writer's own error; any other error came first, and the
        // writer then stopped short of the end because of it
        (Err(e), Err(writer)) if e == writer_stopped() => {
            cleanup();
            return Err(writer.into());
        }
        (Err(e), _) | (Ok(()), Err(e)) => {
            cleanup();
            return Err(e.into());
        }
    };
    timings.encode = stats.encode.as_secs_f64();
    timings.disk = stats.disk.as_secs_f64();

    let samples = out_samples;
    if format == OutputFormat::Raw {
        let mut params = RawParams::new(out_nch, out_rate, SampleFormat::F32, MemoryOrder::TimeMajor);
        params.unit = unit;
        params.samples = Some(samples);
        params.write_sidecar(&output)?;
    }

    let provenance = provenance_path(&output);
    std::fs::write(&provenance, spec.to_json())
        .map_err(|e| PipelineError::Io(format!("{}: {e}", provenance.display())))?;

    Ok(RunReport {
        mode,
        runtime: target.name(),
        stored_upload,
        channels: out_nch,
        samples,
        sample_rate_hz: out_rate,
        windows: schedule.len(),
        bytes,
        output,
        provenance,
        seconds: started.elapsed().as_secs_f64(),
        timings,
    })
}

fn provenance_path(output: &Path) -> PathBuf {
    let mut name = output.file_name().unwrap_or_default().to_os_string();
    name.push(PROVENANCE_SUFFIX);
    output.with_file_name(name)
}
