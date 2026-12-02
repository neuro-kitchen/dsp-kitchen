//! Walking a recording: what every whole-recording job needs, done once. The recording is cut into
//! windows ([`ChunkSchedule`]: each window's own range plus the halo its stages need on each
//! side), each window is read (the next one while the current is processed), filtered on the
//! device by a [`ChainWorkspace`] (integer recordings upload their stored values and are scaled on
//! the device), and the filtered window, halo included, goes to a [`WindowSink`]. A few windows
//! spread over the recording ([`spread_windows`]) are walked first when a job calibrates (a noise
//! level, a threshold).
//!
//! ```text
//! source ─► [window + halo] ─► stages ─► sink
//!   spike detection (dspk-synapse): crossings → dedup → snippets → running averages
//!   live view (dspk-live):          draw the window's own range
//! ```
//!
//! Writing a processed recording is not a sink: `dspk-pipeline`'s run has its own loop (channel
//! subsets, sources joined end to end, a writer thread).
//!
//! A sink sees the halo too: it keeps what lies in [`HaloWindow::valid_global`] (or looks past it,
//! as detection does to space events across window edges).

use cubecl::server::Handle;

use super::chain::StageChain;
use super::workspace::ChainWorkspace;
use crate::base::{ChunkSchedule, DspResult, HaloWindow, RecordingSource, SampleFormat, WindowLoader};

/// What receives each filtered window: `filtered` is the `[channels, window.read_len()]` block on
/// the workspace's device. Any `FnMut(&HaloWindow, Handle) -> DspResult<()>` is a sink.
pub trait WindowSink {
    fn window(&mut self, window: &HaloWindow, filtered: Handle) -> DspResult<()>;
}

impl<T: FnMut(&HaloWindow, Handle) -> DspResult<()>> WindowSink for T {
    fn window(&mut self, window: &HaloWindow, filtered: Handle) -> DspResult<()> {
        self(window, filtered)
    }
}

/// The whole recording of `total_samples` in windows of `batch_samples` own samples with `halos`
/// (`(left, right)`) around each.
pub fn schedule(total_samples: u64, batch_samples: u64, halos: (u64, u64)) -> ChunkSchedule {
    ChunkSchedule::full_recording(total_samples, batch_samples, halos.0, halos.1)
}

/// The halo `(left, right)` windows need for `chain` at `sample_rate`: the chain's settling on each
/// side ([`StageChain::settling`]) plus what the sink reads past a window (`sink_left`,
/// `sink_right`: a snippet's sides, an event spacing).
///
/// # Errors
///
/// [`crate::base::DspError::InvalidConfig`] when a stage's design is invalid at `sample_rate`.
pub fn halos(chain: &StageChain, sample_rate: f64, sink_left: u64, sink_right: u64) -> DspResult<(u64, u64)> {
    let (left, right) = chain.settling(sample_rate).map_err(|e| crate::base::DspError::InvalidConfig(e.to_string()))?;
    Ok((left as u64 + sink_left, right as u64 + sink_right))
}

/// `count` windows of `len` own samples spread evenly over `0..total` (the first at the start, the
/// last at the end), each with `halos`: calibration chunks, a sample of the recording.
pub fn spread_windows(total: u64, count: usize, len: u64, halos: (u64, u64)) -> Vec<HaloWindow> {
    let len = len.clamp(1, total.max(1));
    let n = count.max(1) as u64;
    (0..n)
        .map(|i| {
            let start = if n > 1 { i * (total - len) / (n - 1) } else { 0 };
            HaloWindow::around(i as usize, start..start + len, halos.0, halos.1, total)
        })
        .collect()
}

/// Whether `source` gives its stored integer values (then [`walk`] uploads those and scales them
/// on the device).
pub fn reads_stored(source: &dyn RecordingSource) -> bool {
    let info = source.info();
    matches!(
        info.format,
        SampleFormat::I8
            | SampleFormat::U8
            | SampleFormat::I16
            | SampleFormat::U16
            | SampleFormat::I24
            | SampleFormat::I32
    ) && info.samples > 0
        && source.read_stored(&[0], 0..1, &mut vec![0u8; info.format.bytes()]).is_ok()
}

/// Filters every window of `windows` from `source` with `workspace` and hands it to `sink`, in
/// order. Integer recordings ([`reads_stored`]) upload their stored values and the workspace
/// scales them (its stored scaling is set here); others upload the scaled values.
///
/// # Errors
///
/// When reading `source` fails, a stored window cannot be scaled, or `sink` fails.
pub fn walk(
    source: &dyn RecordingSource,
    workspace: &mut ChainWorkspace,
    windows: &[HaloWindow],
    sink: &mut impl WindowSink,
) -> DspResult<()> {
    let info = source.info();
    let loader = WindowLoader::new(source);
    if reads_stored(source) {
        let gains: Vec<f32> = info.channels.iter().map(|c| c.gain).collect();
        let offsets: Vec<f32> = info.channels.iter().map(|c| c.offset).collect();
        workspace.set_stored_scaling(&gains, &offsets);
        let format = info.format;
        loader.stream_stored(windows, |win, bytes| {
            let filtered = workspace.process_stored_chunk_in_vram(bytes, format, win.read_len())?;
            sink.window(win, filtered)
        })
    } else {
        loader.stream(windows, |win, raw| {
            let filtered = workspace.process_chunk_in_vram(raw, win.read_len());
            sink.window(win, filtered)
        })
    }
}

/// [`walk`] on the scaled values whatever the recording's format (calibration windows, read
/// before the walk sets the workspace's stored scaling).
///
/// # Errors
///
/// When reading `source` fails or `sink` fails.
pub fn walk_scaled(
    source: &dyn RecordingSource,
    workspace: &mut ChainWorkspace,
    windows: &[HaloWindow],
    sink: &mut impl WindowSink,
) -> DspResult<()> {
    WindowLoader::new(source).stream(windows, |win, raw| {
        let filtered = workspace.process_chunk_in_vram(raw, win.read_len());
        sink.window(win, filtered)
    })
}
