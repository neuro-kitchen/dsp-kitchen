//! Live preview of a chain of operations: the recording processed on the device window by
//! window, so an edit shows on what is on screen without writing anything.
//!
//! - The channels of `group` are processed together as one grouped array (references such as CMR
//!   span them).
//! - A block reads its window plus the chain's settling halo on both sides (rounded out to
//!   [`READ_GRID`]), uploads the recording's **stored** values (int16 stays int16; scaled on the
//!   device) and runs the chain: equal to processing the whole recording. Float64 recordings are
//!   scaled on the host (wgpu has no f64), as in the pipeline executor.
//! - **What stays on the device:** the processed block (with half a window of margin each side, so
//!   pans reuse it) and the uploaded input ([`InputCache`]: an edited chain over the same window does
//!   not read and upload it again). A branch reads its prefix's block there ([`Preview::after`]).
//! - **What comes back:** a zoomed-out view's `[min, max]` columns only (reduced on the device, the
//!   chain's trailing pointwise ops folded into the reduction), or the samples read only. A window
//!   wider than one block is processed in tiles, each launched before the last one's columns are
//!   read back.
//! - Where the time went: [`Preview::last_timings`].
//!
//! This is the one place a viewer computes on the device while it draws. A viewer wraps it in
//! its own signal type (what to show for channels outside the group); nothing here knows about
//! views.

use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use cubecl::prelude::Client;
use cubecl::server::Handle;
use dspk::view::envelope::fold::{EMPTY, finish, merge};
use dspk::view::{Columns, OnProgress, PointwiseMap, Progress, Pyramid, envelope_launch_mapped};
use dspk_ops::base::{ComputeTarget, DspError, DspResult, RecordingInfo, RecordingSource, SampleFormat};
use dspk_ops::core::buffer;
use dspk_ops::math::{PointwiseRun, pointwise_op};
use dspk_ops::stages::ChainWorkspace;
use dspk_ops::{Stage, StageChain};
use web_time::Instant;

use super::budget::{DeviceBudget, Holder, next_id, size_class};
use super::{PREVIEW_MAX_TILES, PREVIEW_MAX_VALUES};

mod compute;
mod fill;
mod pyramid;
pub mod tiles;
pub use fill::AHEAD_SECS;
pub use tiles::{TILE_SAMPLES, TileStore};
/// Samples a block's read range is rounded out to (both ends): two chains over one window with
/// slightly different settling halos read the same samples, so the second reuses the first's
/// uploaded input ([`InputCache`]). Applied to every block, so a block is the same whether its input
/// came from the cache or was read again.
const READ_GRID: u64 = 512;

/// Uploaded inputs kept per recording (each one window of the group on the device).
const INPUTS_KEPT: usize = 2;

/// Recent zoomed-out column results kept per preview (Traces + Heatmap + slight resize widths).
const COLUMNS_KEPT: usize = 4;
/// Values a background builder's pass holds (the overview's and the tiles'): 16 MiB a buffer.
const BUILDER_VALUES: usize = 1 << 22;

/// How long one view's request builds pyramid pages in a browser before it is answered (ms).
#[cfg(target_family = "wasm")]
const PYRAMID_FILL_MS: f64 = 120.0;

/// Samples per bucket of an in-memory processed pyramid ([`Pyramid`]).
pub const SUMMARY_BUCKET: u64 = 256;

/// How long a chain is left unchanged (and viewed) before it is frozen: a parameter being dragged
/// makes a new chain per value, and those are not worth processing whole.
#[cfg_attr(target_family = "wasm", allow(dead_code))]
const FREEZE_AFTER_SECS: f64 = 1.5;

/// When an interactive view last ran GPU work (any chain): a background pyramid pass yields while views draw.
static VIEW_AT: Mutex<Option<Instant>> = Mutex::new(None);

/// One freeze pass at a time (each takes the device and the recording's reads for seconds).
#[cfg(not(target_family = "wasm"))]
static FREEZING: Mutex<()> = Mutex::new(());

/// A freeze pass yields this long after an interactive GPU view ran (views first), in seconds.
#[cfg(not(target_family = "wasm"))]
const YIELD_TO_VIEWS_SECS: f64 = 0.3;

/// How a recording's samples go to the device. All give the same values.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PreviewInput {
    /// [`Self::Original`] until [`Self::Frames`] is measured faster on cuda and wgpu.
    #[default]
    Auto,
    /// The group's channels, picked and transposed on the host.
    Original,
    /// The file's interleaved bytes as they are, transposed on the device, where the source stores
    /// them so (`.bin`) and the group is at least half of its channels; else [`Self::Original`].
    Frames,
}

impl PreviewInput {
    /// Every variant and its name.
    pub const ALL: [(Self, &'static str); 3] =
        [(Self::Auto, "auto"), (Self::Original, "original"), (Self::Frames, "frames")];
}

impl std::str::FromStr for PreviewInput {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        Self::ALL
            .iter()
            .find(|(_, n)| *n == s)
            .map(|(v, _)| *v)
            .ok_or_else(|| format!("unknown preview input {s:?}: {}", Self::ALL.map(|(_, n)| n).join(", ")))
    }
}

/// How a processed block leaves the workspace's buffers. Both give the same values.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BlockOutput {
    /// [`Self::Original`] until [`Self::Taken`] is measured faster on cuda and wgpu.
    #[default]
    Auto,
    /// Copied on the device into a buffer of its own.
    Original,
    /// The workspace's buffer itself, the workspace taking a new one.
    Taken,
}

/// What is read on the host for the device.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HostForm {
    /// float32 rows, scaled.
    Scaled,
    /// Rows of stored values.
    Stored,
    /// Interleaved frames of every channel, stored values.
    Frames,
}

/// Samples read on the host: their bytes, type and form.
type HostInput = (Vec<u8>, SampleFormat, HostForm);

/// Where a preview's input comes from.
enum Input {
    /// The recording: read (its stored values, when the source gives them) and uploaded, or taken
    /// from the cache of uploaded windows.
    Recording { stored: bool, cache: Option<Arc<InputCache>> },
    /// Another preview's output, on the device: a branch, whose chain starts with that one's.
    Prefix(Arc<Preview>),
}

/// The uploaded (and scaled) input windows of a recording's groups, kept on the device: a chain
/// edited, or an op turned on or off, runs on the window already uploaded instead of reading and
/// uploading it again. Shared by every preview of a recording ([`super::ProcessedChains`]).
/// Charged to a [`DeviceBudget`] ([`Self::with_budget`]): released, it uploads again.
pub struct InputCache {
    kept: Mutex<Vec<((usize, Vec<usize>, Range<u64>), Handle, u64)>>,
    id: usize,
    budget: Option<Arc<DeviceBudget>>,
}

impl Default for InputCache {
    fn default() -> Self {
        Self { kept: Mutex::default(), id: next_id(), budget: None }
    }
}

impl InputCache {
    /// A cache whose inputs are charged to `budget` (and released when others need the room).
    pub fn with_budget(budget: Arc<DeviceBudget>) -> Arc<Self> {
        let cache = Arc::new(Self { kept: Mutex::default(), id: next_id(), budget: Some(budget.clone()) });
        let weak: Weak<dyn Holder> = Arc::downgrade(&(cache.clone() as Arc<dyn Holder>));
        budget.register(cache.id, weak);
        cache
    }

    fn get(&self, key: &(usize, Vec<usize>, Range<u64>)) -> Option<Handle> {
        let kept = self.kept.lock().unwrap();
        let found = kept.iter().find(|(k, _, _)| k == key).map(|(_, h, _)| h.clone());
        if found.is_some()
            && let Some(b) = &self.budget
        {
            b.touch(self.id);
        }
        found
    }

    #[cfg(not(target_family = "wasm"))]
    fn has(&self, key: &(usize, Vec<usize>, Range<u64>)) -> bool {
        self.kept.lock().unwrap().iter().any(|(k, _, _)| k == key)
    }

    /// Keeps `input` (`bytes` on the device) for `key`, making room in the budget first.
    fn put(&self, key: (usize, Vec<usize>, Range<u64>), input: Handle, bytes: u64, client: &Client) {
        let total = {
            let mut kept = self.kept.lock().unwrap();
            kept.retain(|(k, _, _)| *k != key);
            if kept.len() >= INPUTS_KEPT {
                kept.remove(0);
            }
            kept.iter().map(|(_, _, b)| b).sum::<u64>() + bytes
        };
        if let Some(b) = &self.budget {
            b.make_room(self.id, total, Some(client));
        }
        let mut kept = self.kept.lock().unwrap();
        kept.push((key, input, bytes));
        if let Some(b) = &self.budget {
            b.charge(self.id, kept.iter().map(|(_, _, b)| b).sum(), 0);
        }
    }

    /// Forgets the kept inputs (a batch job takes the device).
    pub fn clear(&self) {
        self.kept.lock().unwrap().clear();
        if let Some(b) = &self.budget {
            b.charge(self.id, 0, 0);
        }
    }
}

impl Holder for InputCache {
    fn release(&self, full: bool) -> Option<u64> {
        if !full {
            return Some(0);
        }
        let mut kept = self.kept.try_lock().ok()?;
        let bytes = kept.iter().map(|(_, _, b)| b).sum();
        kept.clear();
        Some(bytes)
    }
}

/// Where the last view's (or block's) time went, in ms: what a measuring script or the status
/// line reports. Host times always; `steps` (each launched step's device time) only in measuring
/// mode (`DSPK_PREVIEW_TIMING=1`, native), which waits for the device after each step.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PreviewTimings {
    /// Reading the recording on the host (0 when the input was reused or came from a prefix).
    pub read: f64,
    /// Uploading and scaling it (or cropping a prefix's rows).
    pub upload: f64,
    /// Launching the chain (and, in measuring mode, running it).
    pub process: f64,
    /// Each launched step's time, measuring mode only.
    pub steps: Vec<f64>,
    /// Reducing to columns and reading them back (zoomed out), or reading samples back.
    pub readback: f64,
    /// Tiles the window took (1: one block).
    pub tiles: usize,
    /// Whether the uploaded input was reused (an edit, a toggled op).
    pub input_reused: bool,
    /// Bytes every view keeps on the device after this one ([`DeviceBudget::charged`]), and the
    /// budget.
    pub kept_bytes: u64,
    pub budget_bytes: u64,
    /// Bytes the device's memory pools reserve (measuring mode, native only; 0 otherwise).
    pub device_reserved: u64,
}

fn measuring() -> bool {
    !cfg!(target_family = "wasm") && std::env::var_os("DSPK_PREVIEW_TIMING").is_some()
}

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

/// One processed block of the view's channels: its rows over `read` (the interior `range` and
/// the chain's settling halo), channel-major, before the chain's trailing pointwise ops
/// ([`Preview::trailing`]), kept on the device (zoomed-out views of it are reduced there, and pans
/// reuse it), and the interior on the host once samples are read (after the trailing ops).
struct Block {
    range: Range<u64>,
    read: Range<u64>,
    device: Handle,
    client: Client,
    /// Samples on the host: a region of the block (the samples read, with some slack for pans),
    /// channel-major.
    data: Option<(Range<u64>, Vec<f32>)>,
}

struct State {
    workspace: Option<(ChainWorkspace<f32>, usize)>,
    block: Option<Block>,
    /// Recent zoomed-out column results (ring of up to [`COLUMNS_KEPT`] `(range, width, rows)`).
    columns: Vec<(Range<u64>, usize, Vec<[f32; 2]>)>,
    /// The trailing pointwise ops on the device (uploaded once).
    trailing: Option<Arc<PointwiseRun>>,
    /// Whether the last columns answered were all known (false: a pyramid still being built).
    columns_complete: bool,
    timings: PreviewTimings,
    /// The host samples of the block last replaced, kept so the next readback writes into mapped
    /// pages instead of a fresh allocation ([`buffer::download_prefix_into_async`]).
    spare: Vec<f32>,
    /// Processed windows kept on the device for [`Preview::read_pieces`], oldest first.
    windows: Vec<(Range<u64>, Handle)>,
}

impl State {
    fn get_columns(&self, range: &Range<u64>, width: usize) -> Option<Vec<[f32; 2]>> {
        self.columns.iter().find(|(r, w, _)| r == range && *w == width).map(|(_, _, v)| v.clone())
    }

    fn put_columns(&mut self, range: Range<u64>, width: usize, values: Vec<[f32; 2]>) {
        self.columns.retain(|(r, w, _)| *r != range || *w != width);
        if self.columns.len() >= COLUMNS_KEPT {
            self.columns.remove(0);
        }
        self.columns.push((range, width, values));
    }
}

/// The preview of a chain over a group of channels of a recording.
pub struct Preview {
    source: Arc<dyn RecordingSource>,
    input: Input,
    input_way: PreviewInput,
    output_way: BlockOutput,
    /// Channels processed together, in the order they are read (indices of the source).
    group: Vec<usize>,
    /// The source channel each output row stands for: `group` through the chain's reorders.
    out_channels: Vec<usize>,
    /// The chain without its trailing pointwise ops.
    pipeline: StageChain,
    /// The chain's last pointwise ops (`(code, a, b)`): folded into the reduction of a zoomed-out
    /// view (their output is never written), one fused kernel on samples read back.
    trailing: Vec<(u32, f64, f64)>,
    halo: (usize, usize),
    /// Values one block (or tile) may hold: [`PREVIEW_MAX_VALUES`] unless set lower
    /// ([`Self::with_max_values`]).
    max_values: usize,
    state: Mutex<State>,
    /// The recording read ahead for the window a reader said comes next ([`Self::read_ahead`]).
    #[cfg(not(target_family = "wasm"))]
    ahead: Mutex<Option<(Range<u64>, std::thread::JoinHandle<DspResult<HostInput>>)>>,
    /// Held while a block is made for a reader that waits ([`Self::read`]).
    making: Mutex<()>,
    /// This preview in the device budget (charged what it keeps; released when others need room).
    id: usize,
    budget: Arc<DeviceBudget>,
    /// How to make this chain from the recording alone (the source, the channels read, every stage
    /// from the recording on): what the background pyramid builder runs with.
    recipe: (Arc<dyn RecordingSource>, Vec<usize>, Vec<Stage>),
    /// Resumable min/max pyramid of the final op's output (`drv/<drv_uuid>_drv_<source>.minmax`
    /// on disk, or in memory when no recording path is given). Zoomed-out views (> 1 block) are
    /// served directly from it while the background GPU builder fills pages outward from `focus`.
    pyramid: OnceLock<Arc<Pyramid>>,
    #[cfg_attr(target_family = "wasm", allow(dead_code))]
    building_pyramid: Arc<AtomicBool>,
    /// Set on drop to stop the background GPU pyramid builder cleanly (leaving built pages in the
    /// mmapped file).
    pyramid_cancel: Arc<AtomicBool>,
    /// Current viewport center (samples): the background GPU pyramid builder re-reads this before
    /// every segment and always builds the nearest unbuilt page next.
    focus: Arc<AtomicU64>,
    /// Listeners notified as pages of [`Self::pyramid`] complete.
    listeners: Arc<Mutex<Vec<OnProgress>>>,
    /// The newest range asked for at each width. A view's own zoom or pan keeps its width and moves
    /// its range: a request whose width was asked since for another range is stale and stops at its
    /// next tile. Two views of one chain (traces, a heatmap) ask for the same range: neither is
    /// stale.
    latest: Mutex<Vec<(usize, Range<u64>)>>,
    /// Columns being computed, by range and width, with the requests waiting for them: a second
    /// view asking for the same columns waits for the first's and reads them, instead of computing
    /// them again.
    in_flight: Mutex<Vec<((Range<u64>, usize), Vec<std::task::Waker>)>>,
    last_view: Mutex<Instant>,
    me: OnceLock<Weak<Preview>>,
    /// The last op's output kept in tiles ([`TileStore`]): views it covers draw from it.
    tiles: OnceLock<Arc<TileStore>>,
    /// The window the views last asked for and the clock's speed (the tile filler's aim).
    tile_want: Arc<Mutex<fill::TileWant>>,
    /// The tile filler runs.
    #[cfg_attr(target_family = "wasm", allow(dead_code))]
    filling: Arc<AtomicBool>,
}

impl Drop for Preview {
    fn drop(&mut self) {
        self.pyramid_cancel.store(true, Ordering::Relaxed);
    }
}

impl Preview {
    /// The preview of `stages` over `group` (channels of `source`).
    pub fn new(source: Arc<dyn RecordingSource>, group: Vec<usize>, stages: Vec<Stage>) -> DspResult<Self> {
        let info = source.info();
        // Stored values go to the device as they are (int16 stays int16, scaled there) when the
        // source can give them: asked once, on one sample. Float64 (wgpu has none) and sources
        // without stored reads are scaled on the host and sent as float32
        let mut probe = vec![0u8; group.len().min(1) * info.format.bytes()];
        let stored = !matches!(info.format, SampleFormat::F16 | SampleFormat::F64)
            && (info.samples == 0 || source.read_stored(&group[..group.len().min(1)], 0..1, &mut probe).is_ok());
        Self::with_input(source, Input::Recording { stored, cache: None }, group, stages)
    }

    /// A branch: `stages` run on `prefix`'s output, on the device (no read back and upload in
    /// between). The branch's rows are the prefix's output rows, in its order.
    pub fn after(prefix: Arc<Preview>, stages: Vec<Stage>) -> DspResult<Self> {
        let (source, group) = (prefix.source.clone(), prefix.out_channels.clone());
        Self::with_input(source, Input::Prefix(prefix), group, stages)
    }

    fn with_input(
        source: Arc<dyn RecordingSource>,
        input: Input,
        group: Vec<usize>,
        stages: Vec<Stage>,
    ) -> DspResult<Self> {
        let rate = source.info().sample_rate_hz();
        let full = StageChain::with_stages(stages.clone());
        let halo = full.settling(rate)?;
        let mut out_channels = group.clone();
        for stage in full.stages() {
            if let Stage::ReorderChannels { order } = stage {
                if order.len() != out_channels.len() || order.iter().any(|&i| i >= out_channels.len()) {
                    return Err(DspError::InvalidConfig(format!(
                        "a reorder of {} channels over {}",
                        order.len(),
                        out_channels.len()
                    )));
                }
                out_channels = order.iter().map(|&i| out_channels[i]).collect();
            }
        }
        // The chain's trailing pointwise ops run with the reduction or the read back
        let keep = stages.iter().rposition(|s| pointwise_op(s).is_none()).map_or(0, |i| i + 1);
        let trailing = stages[keep..].iter().filter_map(pointwise_op).collect();
        let pipeline = StageChain::with_stages(stages[..keep].to_vec());
        let state = State {
            workspace: None,
            block: None,
            columns: Vec::new(),
            trailing: None,
            columns_complete: true,
            timings: PreviewTimings::default(),
            spare: Vec::new(),
            windows: Vec::new(),
        };
        // A branch shares its prefix's budget; its recipe is the prefix's then its own stages
        let (budget, recipe) = match &input {
            Input::Prefix(p) => (
                p.budget.clone(),
                (p.recipe.0.clone(), p.recipe.1.clone(), p.recipe.2.iter().chain(&stages).cloned().collect()),
            ),
            Input::Recording { .. } => (DeviceBudget::global(), (source.clone(), group.clone(), stages.clone())),
        };
        let mut preview = Self {
            source,
            input,
            input_way: PreviewInput::Auto,
            output_way: BlockOutput::Auto,
            group,
            out_channels,
            pipeline,
            trailing,
            halo,
            max_values: PREVIEW_MAX_VALUES,
            state: Mutex::new(state),
            #[cfg(not(target_family = "wasm"))]
            ahead: Mutex::new(None),
            making: Mutex::new(()),
            id: next_id(),
            budget,
            recipe,
            pyramid: OnceLock::new(),
            building_pyramid: Arc::new(AtomicBool::new(false)),
            pyramid_cancel: Arc::new(AtomicBool::new(false)),
            focus: Arc::new(AtomicU64::new(0)),
            listeners: Arc::new(Mutex::new(Vec::new())),
            latest: Mutex::new(Vec::new()),
            in_flight: Mutex::new(Vec::new()),
            last_view: Mutex::new(Instant::now()),
            me: OnceLock::new(),
            tiles: OnceLock::new(),
            tile_want: Arc::new(Mutex::new(fill::TileWant::default())),
            filling: Arc::new(AtomicBool::new(false)),
        };
        preview.max_values = preview.max_values_for_budget(PREVIEW_MAX_VALUES);
        Ok(preview)
    }

    /// Full-size buffers one block needs at once (its input, the workspace's ping-pong, upload and
    /// unpack buffers, the block kept, the next tile in flight): a block's values are at most the
    /// budget over this many float32 buffers.
    const BUFFERS_PER_BLOCK: u64 = 8;

    /// `max_values`, lowered so one block fits the budget ([`Self::BUFFERS_PER_BLOCK`]).
    fn max_values_for_budget(&self, max_values: usize) -> usize {
        let fits = (self.budget.limit() / (4 * Self::BUFFERS_PER_BLOCK)) as usize;
        max_values.min(fits.max(1 << 20))
    }

    /// The same preview charged to `budget` instead of the process's ([`DeviceBudget::global`]).
    pub fn with_budget(mut self, budget: Arc<DeviceBudget>) -> Self {
        self.budget = budget;
        self.max_values = self.max_values_for_budget(self.max_values);
        self
    }

    /// Enters `preview` in its budget (where it is wrapped in an `Arc`): from then on other
    /// previews' room may be made by releasing its device memory.
    pub fn register(preview: &Arc<Preview>) {
        let weak: Weak<dyn Holder> = Arc::downgrade(&(preview.clone() as Arc<dyn Holder>));
        preview.budget.register(preview.id, weak);
        let _ = preview.me.set(Arc::downgrade(preview));
    }

    /// A window `range` is asked for that is wider than one block: steer the processed pyramid
    /// builder here immediately.
    pub fn want_overview(&self, range: &Range<u64>) {
        self.focus.store((range.start + range.end) / 2, Ordering::Relaxed);
        self.start_pyramid_builder(true);
    }

    /// Whether a window of `samples` is processed exactly now: in one block or in a few tiles.
    fn exact_now(&self, samples: u64) -> bool {
        self.fits_one_block(samples)
            || self.tile_samples().is_some_and(|t| samples.div_ceil(t as u64) as usize <= PREVIEW_MAX_TILES)
    }

    /// The budget this preview is charged to.
    pub fn budget(&self) -> &Arc<DeviceBudget> {
        &self.budget
    }

    /// The device bytes `state` keeps, and how many of them are the workspace's.
    fn kept(&self, state: &State) -> (u64, u64) {
        let ws = state.workspace.as_ref().map_or(0, |(ws, _)| ws.device_bytes());
        let block = state.block.as_ref().map_or(0, |b| self.block_bytes(&b.read));
        (ws + block + self.windows_bytes(state), ws)
    }

    /// The bytes of the windows kept for [`Self::read_pieces`].
    fn windows_bytes(&self, state: &State) -> u64 {
        let rows = self.out_channels.len() as u64;
        state.windows.iter().map(|(r, _)| rows * (r.end - r.start) * 4).sum()
    }

    /// The bytes of a processed block over `read` (allocated in a size class).
    fn block_bytes(&self, read: &Range<u64>) -> u64 {
        (self.group.len() * size_class((read.end - read.start) as usize) * 4) as u64
    }

    /// Charges what this preview keeps now, and records it in the timings.
    fn charge(&self, state: &mut State) {
        let (bytes, ws) = self.kept(state);
        self.budget.charge(self.id, bytes, ws);
        state.timings.kept_bytes = self.budget.charged();
        state.timings.budget_bytes = self.budget.limit();
    }

    /// Makes room in the budget for a block over `read` (with `tiles` blocks in flight) before it
    /// is made: the block, its input and a workspace for it, what this preview keeps now included.
    fn make_room(&self, read: &Range<u64>, tiles: u64, client: Option<&Client>) {
        // Every buffer a block holds while it is made (input, upload and unpack, the workspace's
        // ping-pong and scratch, its own copy, the reduction), per tile in flight
        let rows = self.block_bytes(read);
        self.budget.make_room(self.id, (1 + tiles) * Self::BUFFERS_PER_BLOCK * rows / 2, client);
    }

    /// The same preview reading its recording's input through `cache` (shared by a recording's
    /// previews): a chain edited over a window already uploaded does not read it again.
    pub fn with_input_cache(mut self, cache: Arc<InputCache>) -> Self {
        if let Input::Recording { cache: c, .. } = &mut self.input {
            *c = Some(cache);
        }
        self
    }

    /// The same preview with blocks and tiles of at most `max_values` values (a smaller device;
    /// tests make tiles of a small recording with it).
    pub fn with_max_values(mut self, max_values: usize) -> Self {
        self.max_values = self.max_values_for_budget(max_values);
        self
    }

    /// The source previewed.
    pub fn source(&self) -> Arc<dyn RecordingSource> {
        self.source.clone()
    }

    /// The recording being previewed.
    pub fn info(&self) -> &RecordingInfo {
        self.source.info()
    }

    /// The source channel each output row stands for (the read channels through the reorders).
    pub fn out_channels(&self) -> &[usize] {
        &self.out_channels
    }

    /// Whether the last zoomed-out columns were all known (false while a summary is built: ask
    /// again for more).
    pub fn columns_complete(&self) -> bool {
        self.state.lock().unwrap().columns_complete
    }

    /// Where the last view's time went ([`PreviewTimings`]).
    pub fn last_timings(&self) -> PreviewTimings {
        self.state.lock().unwrap().timings.clone()
    }

    /// Whether a window of `samples` samples is previewed processed: any zoom level when a
    /// processed pyramid is attached, else up to [`PREVIEW_MAX_TILES`] tiles.
    pub fn covers(&self, samples: u64) -> bool {
        self.pyramid.get().is_some() || self.exact_now(samples)
    }

    /// Whether a window of `samples` samples is processed in one block.
    pub fn fits_one_block(&self, samples: u64) -> bool {
        self.block_values(samples) <= self.max_values
    }

    /// Whether reading `range` is a pan from the kept block (overlapping it, or within one
    /// window of it): only then is half a window of slack on each side worth computing. Windows
    /// far apart (curation's waveform windows, a jump) are made exactly.
    pub fn is_pan(&self, range: &Range<u64>) -> bool {
        let len = range.end - range.start;
        self.state
            .lock()
            .unwrap()
            .block
            .as_ref()
            .is_some_and(|b| range.start < b.range.end + len && b.range.start < range.end + len)
    }

    /// Interior samples of one tile (a tile holds them, the chain's halo and the read grid's
    /// rounding within [`PREVIEW_MAX_VALUES`]), or `None` when those alone fill a tile.
    fn tile_samples(&self) -> Option<usize> {
        (self.max_values / self.group.len().max(1))
            .checked_sub(self.halo.0 + self.halo.1 + 2 * READ_GRID as usize)
            .filter(|&t| t > 0)
    }

    fn block_values(&self, samples: u64) -> usize {
        self.group.len() * (samples as usize + self.halo.0 + self.halo.1 + 2 * READ_GRID as usize)
    }

    /// The samples read for `want`: `want` and the chain's settling halo, rounded out to
    /// [`READ_GRID`] (clipped to the recording).
    fn read_range(&self, want: &Range<u64>) -> Range<u64> {
        let total = self.source.info().samples;
        // A branch reads its prefix's rows on the device: exactly what it needs (the grid is for
        // sharing reads of the recording)
        if matches!(self.input, Input::Prefix(_)) {
            return want.start.saturating_sub(self.halo.0 as u64)..(want.end + self.halo.1 as u64).min(total);
        }
        let start = want.start.saturating_sub(self.halo.0 as u64) / READ_GRID * READ_GRID;
        let end = (want.end + self.halo.1 as u64).div_ceil(READ_GRID).saturating_mul(READ_GRID).min(total);
        start..end
    }

    /// The block to compute for `range`: the samples kept (`want`, with half a window of margin
    /// each side when `slack` and it fits the budget, so small pans reuse it) and the samples
    /// read ([`Self::read_range`] of `want`).
    fn plan(&self, range: Range<u64>, slack: bool) -> (Range<u64>, Range<u64>) {
        let total = self.source.info().samples;
        let len = range.end - range.start;
        let margin = if slack && self.block_values(2 * len) <= self.max_values { len / 2 } else { 0 };
        let mut want = range.start.saturating_sub(margin)..(range.end + margin).min(total);
        // A branch keeps within its prefix's block when that holds what it needs for `range`: its
        // input is then read there, not computed again over a slightly wider window
        if let Input::Prefix(p) = &self.input
            && let Some(kept) = p.state.lock().unwrap().block.as_ref().map(|b| b.range.clone())
        {
            let lo = if kept.start == 0 { 0 } else { kept.start + self.halo.0 as u64 };
            let hi = if kept.end >= total { total } else { kept.end.saturating_sub(self.halo.1 as u64) };
            if lo <= range.start && range.end <= hi {
                want = want.start.max(lo)..want.end.min(hi);
            }
        }
        let read = self.read_range(&want);
        (want, read)
    }

    /// The workspace kept from an earlier block when it holds `n` samples, else a new one.
    fn workspace(&self, state: &mut State, n: usize) -> DspResult<(ChainWorkspace<f32>, usize)> {
        if let Some((ws, cap)) = state.workspace.take().filter(|(_, cap)| *cap >= n) {
            return Ok((ws, cap));
        }
        // Sized in a class: the next window of a nearby size reuses it (and its buffers' pages)
        let n = size_class(n);
        let client = Self::client()?;
        let rate = self.source.info().sample_rate_hz();
        let mut ws = ChainWorkspace::<f32>::new(client, self.pipeline.clone(), self.group.len(), n, rate)?;
        // Stored values are scaled on the device; values already scaled on the host pass through
        let info = self.source.info();
        let stored = matches!(self.input, Input::Recording { stored: true, .. });
        let (gains, offsets): (Vec<f32>, Vec<f32>) = if stored {
            self.group.iter().map(|&c| (info.channels[c].gain, info.channels[c].offset)).unzip()
        } else {
            (vec![1.0; self.group.len()], vec![0.0; self.group.len()])
        };
        ws.set_stored_scaling(&gains, &offsets);
        Ok((ws, n))
    }

    /// The default compute target's client (where previews run).
    /// Stops this chain's background work (its overview builder and tile filler): it was replaced.
    pub fn stop_background(&self) {
        self.pyramid_cancel.store(true, Ordering::Relaxed);
    }

    /// Asks the device's memory pool to give back what no buffer uses any more (a replaced
    /// chain's), after `delay` (the views drop the old chain when they draw the new one). Off the
    /// browser, on a thread of its own.
    pub fn release_unused_memory(delay: std::time::Duration) {
        #[cfg(not(target_family = "wasm"))]
        {
            let _ = std::thread::Builder::new().name("dspk-release".into()).spawn(move || {
                std::thread::sleep(delay);
                if let Ok(client) = Self::client()
                    && let Err(e) = client.memory_cleanup()
                {
                    tracing::debug!("device memory cleanup: {e:?}");
                }
            });
        }
        #[cfg(target_family = "wasm")]
        let _ = delay;
    }

    fn client() -> DspResult<Client> {
        ComputeTarget::from_env().and_then(ComputeTarget::client).map_err(|e| DspError::ComputeError(e.to_string()))
    }

    /// The trailing pointwise ops on `client` (uploaded on first use), if the chain has any.
    fn trailing_run(&self, client: &Client) -> Option<Arc<PointwiseRun>> {
        if self.trailing.is_empty() {
            return None;
        }
        let mut state = self.state.lock().unwrap();
        Some(
            state.trailing.get_or_insert_with(|| Arc::new(PointwiseRun::upload::<f32>(client, &self.trailing))).clone(),
        )
    }

    /// `group`'s samples from `source` over `read` as the device takes them: stored values as they
    /// are, else float32 scaled on the host (scaling 1, 0 on the device).
    fn read_host_input(
        source: &dyn RecordingSource,
        group: &[usize],
        form: HostForm,
        read: &Range<u64>,
    ) -> DspResult<HostInput> {
        let (n, nch) = ((read.end - read.start) as usize, group.len());
        let format = source.info().format;
        if form == HostForm::Frames {
            let mut bytes = vec![0u8; source.info().channel_count() * n * format.bytes()];
            if source.read_stored_frames(read.clone(), &mut bytes)? {
                return Ok((bytes, format, HostForm::Frames));
            }
        }
        if form != HostForm::Scaled {
            let mut bytes = vec![0u8; nch * n * format.bytes()];
            source.read_stored(group, read.clone(), &mut bytes).map(|_| (bytes, format, HostForm::Stored))
        } else {
            let mut values = vec![0.0f32; nch * n];
            source
                .read(group, read.clone(), &mut values)
                .map(|_| (values.iter().flat_map(|v| v.to_le_bytes()).collect(), SampleFormat::F32, HostForm::Scaled))
        }
    }

    /// How this preview reads the recording ([`PreviewInput`]).
    fn host_form(&self) -> HostForm {
        match self.input {
            Input::Recording { stored: true, .. } => {
                // A small group of a wide file: rows (frames would send channels nobody reads)
                let frames = self.input_way == PreviewInput::Frames
                    && 2 * self.group.len() >= self.source.info().channel_count()
                    && self.source.read_stored_frames(0..0, &mut []).unwrap_or(false);
                if frames { HostForm::Frames } else { HostForm::Stored }
            }
            _ => HostForm::Scaled,
        }
    }

    /// The same, its samples sent to the device as `way` (set before it is shared).
    pub fn with_input_way(mut self, way: PreviewInput) -> Self {
        self.input_way = way;
        self
    }

    /// The same, its blocks leaving the workspace as `way` (set before it is shared).
    pub fn with_output_way(mut self, way: BlockOutput) -> Self {
        self.output_way = way;
        self
    }

    /// The group's samples over `read` as the device takes them.
    fn host_input(&self, read: &Range<u64>) -> DspResult<HostInput> {
        Self::read_host_input(self.source.as_ref(), &self.group, self.host_form(), read)
    }

    #[cfg(not(target_family = "wasm"))]
    fn spawn_prefetch(
        &self,
        next_after: Range<u64>,
    ) -> Option<(Range<u64>, std::thread::JoinHandle<DspResult<HostInput>>)> {
        let Input::Recording { cache, .. } = &self.input else { return None };
        let key = (Arc::as_ptr(&self.source) as *const () as usize, self.group.clone(), next_after.clone());
        if cache.as_ref().is_some_and(|c| c.has(&key)) {
            return None;
        }
        let (source, group, form, read) =
            (self.source.clone(), self.group.clone(), self.host_form(), next_after.clone());
        let handle = std::thread::Builder::new()
            .name("dspk-tile-read".into())
            .spawn(move || Self::read_host_input(source.as_ref(), &group, form, &read))
            .ok()?;
        Some((next_after, handle))
    }

    /// Reads the recording for the window `range` on a thread of its own, for a reader that goes
    /// through windows in order (the device works on one while the next is read). Only the newest
    /// is kept, and nothing is read that the device already holds. Nothing in a browser.
    pub fn read_ahead(&self, range: Range<u64>) {
        #[cfg(not(target_family = "wasm"))]
        if self.fits_one_block(range.end - range.start) {
            let (_, read) = self.plan(range, false);
            let mut ahead = self.ahead.lock().unwrap_or_else(|e| e.into_inner());
            if ahead.as_ref().is_none_or(|(r, _)| *r != read) {
                *ahead = self.spawn_prefetch(read);
            }
        }
        #[cfg(target_family = "wasm")]
        let _ = range;
    }

    /// Whether `count` windows of `len` samples fit what [`Self::read_pieces`] may keep.
    pub fn keeps_windows(&self, len: u64, count: usize) -> bool {
        let bytes = (self.out_channels.len() as u64 * len * 4).saturating_mul(count as u64);
        !cfg!(target_family = "wasm") && self.fits_one_block(len) && bytes <= self.windows_limit()
    }

    /// Bytes of windows kept at most: a quarter of the device budget.
    fn windows_limit(&self) -> u64 {
        self.budget.limit() / 4
    }
}

impl Holder for Preview {
    /// Frees the workspace (`full == false`: a chain off screen keeps only its result) or the block
    /// too (the chain is made again when a view asks for it). Busy while a block is made or read.
    fn release(&self, full: bool) -> Option<u64> {
        let _making = self.making.try_lock().ok()?;
        let mut state = self.state.try_lock().ok()?;
        let ws = state.workspace.take().map_or(0, |(ws, _)| ws.device_bytes());
        let block = if full { state.block.take().map_or(0, |b| self.block_bytes(&b.read)) } else { 0 };
        if full {
            state.spare = Vec::new();
        }
        let windows = if full { self.windows_bytes(&state) } else { 0 };
        if full {
            state.windows = Vec::new();
        }
        Some(ws + block + windows)
    }
}

/// How a view's op chain is previewed, as the pipeline runs it.
pub struct ViewPlan {
    /// Source channels read, in order.
    pub group: Vec<usize>,
    /// Device steps and their keys (for sharing computed prefixes).
    pub steps: Vec<(String, Stage)>,
    /// Source channels shown, in order.
    pub shown: Vec<usize>,
    /// Whitening steps (by index in `steps`, identities until fitted) and how to fit them.
    pub fits: Vec<(usize, crate::WhitenFit)>,
}

/// The plan of `ops` (a view's enabled ops, in order) over `group` (the channels the view
/// starts with), planned as every chain is ([`crate::chain`], for a view): `group`, the channels
/// read (through the remaps that open the chain: they fold into the read and may drop); `steps`,
/// the processing on the device with each step's key (a remap between processing steps reorders
/// there and keeps every channel); `shown`, the channels it ends with (through the remaps after
/// the last processing step: they may drop). Resampling and crossings are not previewed (the view
/// shows the signal before them). `base_dir`: where a remap's channel-map file is read.
pub fn view_plan(ops: &[&crate::Node], group: Vec<usize>, base_dir: &std::path::Path) -> Result<ViewPlan, String> {
    use crate::chain::{Purpose, Step, plan_chain, refusals_text};
    let nodes: Vec<(String, crate::Node)> =
        ops.iter().enumerate().map(|(i, n)| (format!("op {}", i + 1), (*n).clone())).collect();
    let plan = plan_chain(&nodes, &group, Purpose::View, Some(base_dir)).map_err(|r| refusals_text(&r))?;
    let fits = plan
        .steps
        .iter()
        .enumerate()
        .filter_map(|(i, s)| if let Step::Whiten(fit) = &s.step { Some((i, *fit)) } else { None })
        .collect();
    let steps = plan.stages(|_, channels| Stage::SpatialWhitening(crate::unfitted_whitening(channels)));
    Ok(ViewPlan { group: plan.read.clone(), steps, shown: plan.shown(), fits })
}
