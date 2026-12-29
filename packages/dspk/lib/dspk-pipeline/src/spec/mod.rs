//! The pipeline spec: nodes (one operation each) connected by edges, versioned.
//!
//! JSON is the canonical form (written next to every output, sent over the network, stored as
//! provenance); TOML is accepted for files written by hand. Both parse into [`PipelineSpec`].
//! Unknown fields are errors, so a misspelt option fails instead of silently taking its default.
//!
//! Spec version 1 runs a chain — one `read`, processing nodes, one `write` — or a tree of them
//! from one `read`: every node has one input, outputs may branch, each `write` ends a branch
//! ([`PipelineSpec::branches`]); the recording is then read once for every branch.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use dspk_ops::Stage;
use dspk_ops::base::{ChannelMap, ChannelPair};
use dspk_ops::core::EdgeMode;
use dspk_ops::filter::design::DEFAULT_BUTTERWORTH_ORDER;
use dspk_ops::filter::fir::{FIR_DEFAULT_EDGE, GAUSSIAN_DEFAULT_EDGE};
use dspk_ops::filter::non_linear::{MEDIAN_DEFAULT_EDGE, TEAGER_KAISER_DEFAULT_EDGE};
use dspk_ops::filter::{FilterBand, FilterDesign, FilterMode, FilterSpec, FilterStart, Section, Sos};
use dspk_ops::math::Elementwise;
use dspk_ops::resampler::FirWindow;
use dspk_ops::resampler::poly::{RESAMPLE_POLY_DEFAULT_EDGE, RESAMPLE_POLY_WINDOW};
use dspk_ops::spatial::SurfaceLaplacian;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::PipelineError;

/// The spec version this crate reads and writes (`dspk_pipeline` field).
pub const SPEC_VERSION: u32 = 1;

/// Samples per channel in each window the executor processes (2.2 s at 30 kHz).
pub const DEFAULT_CHUNK_SAMPLES: usize = 65_536;

/// A pipeline: operations (nodes, by id) and the edges between them.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PipelineSpec {
    /// Spec version; must equal [`SPEC_VERSION`].
    pub dspk_pipeline: u32,
    /// Free-form name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// Every operation, by node id.
    pub nodes: BTreeMap<String, Node>,
    /// `[from, to]` node ids.
    pub edges: Vec<(String, String)>,
    #[serde(default)]
    pub execution: Execution,
}

/// One operation. `read` and `write` are the ends; the others mirror `dspk.ops.stage`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum Node {
    /// The input recording(s): `path` (one file, or a glob such as `sessions/*.bin`, which runs the
    /// pipeline once per match) or `inputs` (a list of paths / globs and merges, run one after the
    /// other). A merge reads several recordings as one, channels side by side. Relative paths are
    /// relative to the spec file. With several inputs the write path needs `{stem}` or `{index}`.
    Read {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        path: Option<PathBuf>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        inputs: Option<Vec<Input>>,
        /// Source id within the file (`dspk::io::sources`; with `path` only); default: the file's
        /// default source.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        source: Option<String>,
        /// Channels to read, in this order; default: all.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        channels: Option<Vec<usize>>,
        /// First sample to process (samples, not seconds, so a range is exact); default: 0.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        start: Option<u64>,
        /// Sample after the last one to process; default: the end of the recording. Halos of
        /// window mode may read real data outside `start..stop`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        stop: Option<u64>,
    },
    /// The output file, float32 whatever the input's stored type (every recording processed by
    /// a pipeline comes out in the same form). Relative paths are relative to the spec file.
    Write {
        path: PathBuf,
        #[serde(default)]
        format: OutputFormat,
        /// Zarr only: chunk compression; default zstd level 3 (`dspk::io::DEFAULT_ZARR_COMPRESSION`).
        /// Chunks are compressed and stored in parallel.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        compression: Option<Compression>,
        /// Zarr only: samples per chunk along time (every chunk spans all channels); default
        /// `dspk::io::generic::zarr_traces::DEFAULT_CHUNK_SAMPLES` (5000).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        chunk_samples: Option<usize>,
        /// Write in parallel (Zarr: chunks compressed and stored on several threads; raw: frames
        /// built on several threads); default `true`. `false` writes on one thread (e.g. a
        /// machine busy with other work, or to compare).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        parallel: Option<bool>,
    },
    /// `y = alpha * x + beta`.
    Scale {
        alpha: f32,
        #[serde(default)]
        beta: f32,
    },
    /// `y = x - baseline`.
    SubtractBaseline { baseline: f32 },
    /// `y = clip(x, min, max)`.
    Clamp { min: f32, max: f32 },
    /// `y = |x|` (full-wave rectification; then a low-pass gives an EMG envelope).
    Rectify {},
    /// `y = x²` (instantaneous power; then a moving average and `sqrt` give a moving RMS).
    Square {},
    /// `y = √x`, negative values taken as 0.
    Sqrt {},
    /// `y = log₁₀ |x|`, magnitudes below 1e-12 taken as 1e-12.
    Log10 {},
    /// Surface Laplacian of an electrode grid of `[rows, cols]` (channels in row-major order:
    /// channel `r · cols + c`): each channel minus the mean of its orthogonal neighbours, which
    /// removes what volume conduction spreads over the grid (HD-EMG, ECoG). The chain's channels
    /// must number `rows · cols`.
    Laplacian { grid: [usize; 2] },
    /// Spatial whitening (global ZCA): decorrelates the channels and gives each unit variance, as
    /// sorters do before detection. Fitted before the run on the signal the nodes before it
    /// produce: `fit_s` seconds in `chunks` chunks spread over the recording; `epsilon`
    /// regularises the covariance (in the signal's unit squared).
    Whiten {
        #[serde(default = "default_whiten_epsilon")]
        epsilon: f32,
        #[serde(default = "default_whiten_fit_s")]
        fit_s: f64,
        #[serde(default = "default_whiten_chunks")]
        chunks: usize,
    },
    /// IIR filter designed for the recording's sample rate.
    Iir {
        band: Band,
        /// Hz: one value (lowpass, highpass) or `[low, high]` (bandpass, bandstop).
        cutoff: Vec<f64>,
        #[serde(default = "default_order")]
        order: usize,
        #[serde(default)]
        design: Design,
        /// Pass-band ripple, chebyshev1 only.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        ripple_db: Option<f64>,
        #[serde(default)]
        mode: Mode,
        #[serde(default)]
        start: Start,
    },
    /// Second-order notch (`scipy.signal.iirnotch`).
    Notch {
        freq: f64,
        q: f64,
        #[serde(default)]
        mode: Mode,
        #[serde(default)]
        start: Start,
    },
    /// Explicit second-order sections `[b0, b1, b2, a0, a1, a2]` (scipy layout), already designed
    /// for the recording's sample rate.
    Sos {
        sections: Vec<[f64; 6]>,
        #[serde(default)]
        mode: Mode,
        #[serde(default)]
        start: Start,
    },
    /// FIR filter with explicit `taps` (design them with `dspk.ops.filter.firwin` or scipy):
    /// causal, or `centered` (odd number of taps around each sample).
    Fir {
        taps: Vec<f32>,
        #[serde(default)]
        centered: bool,
        #[serde(default = "default_fir_edge")]
        edge: Edge,
    },
    /// Resampling by `up / down` (`scipy.signal.resample_poly`: polyphase FIR, Kaiser `beta`
    /// window); must be the last node before `write`. The output's sample rate is
    /// `rate · up / down`; with a `read` range, its `start` must be a multiple of `down`.
    Resample {
        up: usize,
        down: usize,
        #[serde(default = "default_resample_beta")]
        beta: f64,
        #[serde(default = "default_resample_edge")]
        edge: Edge,
    },
    /// Channels reordered, dropped and renamed by pairs, like a hardware channel mapper: `pairs`
    /// written here (`base` 0, or 1 for 1-based numbers), or `path` to a map file (`.toml` /
    /// `.json` with the pairs under `remap`; relative to the spec file). Output channel `to` reads
    /// input `from`; inputs left out are dropped. Right after `read` (or another remap): it folds
    /// into the read, at no cost.
    Remap {
        #[serde(default = "default_channel_base")]
        base: usize,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        pairs: Vec<ChannelPair>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        path: Option<PathBuf>,
    },
    /// Common average reference.
    Car {},
    /// Common median reference.
    Cmr {},
    /// Zero-phase Gaussian smoothing.
    GaussianSmooth {
        sigma_samples: f32,
        #[serde(default = "default_gaussian_edge")]
        edge: Edge,
    },
    /// Running median over an odd `width`.
    Median {
        width: usize,
        #[serde(default = "default_median_edge")]
        edge: Edge,
    },
    /// Teager–Kaiser energy.
    TeagerKaiser {
        #[serde(default = "default_teager_kaiser_edge")]
        edge: Edge,
    },
    /// Threshold crossings as events (`dspk_ops::crossings`): an event starts where a channel
    /// crosses `level` and ends where it crosses back past `release` (default: `level`, a plain
    /// threshold crossing; between the baseline and the level it keeps noise around the level from
    /// splitting events). Events shorter than `min_duration_ms` are dropped; onsets within
    /// `refractory_ms` after an event's end are ignored. The last processing node: the `write`
    /// after it (remaps may come between) has `format = "events"`. E.g. EMG contractions:
    /// band-pass → rectify → low-pass → crossings.
    Crossings {
        /// In the signal's unit (after the nodes before).
        level: f32,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        release: Option<f32>,
        #[serde(default)]
        direction: Direction,
        #[serde(default)]
        min_duration_ms: f64,
        #[serde(default)]
        refractory_ms: f64,
    },
    /// Your Python or Rust function (`@dspk.op`, or `kitchen:` header lines; kitchen-scripts) run
    /// on the host after the device stages, window by window with the halo it declares: the last
    /// processing node of a batch run (no remap after it). It takes the signal `(channels,
    /// samples)` and returns the same shape. `path` is relative to the spec file; `params` are its
    /// parameters away from their defaults. A view shows the signal before it; a live chain
    /// refuses it.
    Script {
        path: PathBuf,
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
        params: BTreeMap<String, serde_json::Value>,
    },
}

impl Node {
    /// The version of the op's numbers. Raise an op's number when the same input and parameters
    /// give other numbers (its stage in `dspk-ops` included): the overviews, tiles and results
    /// kept from before then no longer match. The content of a file the node names (a script, a
    /// channel map) is not in it: [`crate::chain::step_key`] adds it.
    pub fn version(&self) -> u32 {
        match self {
            Node::Read { .. } => 1,
            Node::Write { .. } => 1,
            Node::Scale { .. } => 1,
            Node::SubtractBaseline { .. } => 1,
            Node::Clamp { .. } => 1,
            Node::Rectify {} => 1,
            Node::Square {} => 1,
            Node::Sqrt {} => 1,
            Node::Log10 {} => 1,
            Node::Laplacian { .. } => 1,
            Node::Whiten { .. } => 1,
            Node::Iir { .. } => 1,
            Node::Notch { .. } => 1,
            Node::Sos { .. } => 1,
            Node::Fir { .. } => 1,
            Node::Resample { .. } => 1,
            Node::Remap { .. } => 1,
            Node::Car {} => 1,
            Node::Cmr {} => 1,
            Node::GaussianSmooth { .. } => 1,
            Node::Median { .. } => 1,
            Node::TeagerKaiser { .. } => 1,
            Node::Crossings { .. } => 1,
            Node::Script { .. } => 1,
        }
    }
}

/// Which way a `crossings` node's signal goes past its level: `rising` (up through a level above
/// the baseline), `falling` (down through a level below it) or `both` (past `+|level|` upwards or
/// `−|level|` downwards; an event's sign is its peak's).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Direction {
    #[default]
    Rising,
    Falling,
    Both,
}

impl From<Direction> for dspk_ops::crossings::Direction {
    fn from(d: Direction) -> Self {
        match d {
            Direction::Rising => dspk_ops::crossings::Direction::Rising,
            Direction::Falling => dspk_ops::crossings::Direction::Falling,
            Direction::Both => dspk_ops::crossings::Direction::Both,
        }
    }
}

/// One input of a `read` node: a path (or glob), or several recordings merged side by side.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum Input {
    Path(PathBuf),
    Merge {
        /// The recordings, in channel order; same sample rate and length.
        merge: Vec<MergePart>,
    },
}

/// One recording of a merge.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MergePart {
    pub path: PathBuf,
    /// Source id within the file; default: the file's default source.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    /// Channels taken from this recording, in order; default: all.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub channels: Option<Vec<usize>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum OutputFormat {
    /// Raw float32, time-major, with a JSON sidecar (`.meta`).
    #[default]
    Raw,
    /// Zarr `/traces`, float32.
    Zarr,
    /// The events of a `crossings` node, by the path's extension: `.zarr` a Zarr group (arrays
    /// `channel`, `onset_sample`, `offset_sample`, `peak_sample`, `peak_value`; the sample rate and
    /// channel names as attributes), `.csv` CSV, anything else Parquet. The tables have one row per
    /// event (`channel`, `channel_name`,
    /// `onset_sample`, `offset_sample`, `peak_sample`, `peak_value`, `onset_s`, `offset_s`,
    /// `duration_s`; samples of the recording, an empty offset when the range ended inside the
    /// event).
    Events,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Band {
    Lowpass,
    Highpass,
    Bandpass,
    Bandstop,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Design {
    #[default]
    Butterworth,
    Chebyshev1,
    Bessel,
}

/// `forward_backward`: zero phase (`sosfiltfilt`); `forward`: causal (`sosfilt`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Mode {
    #[default]
    ForwardBackward,
    Forward,
}

/// How a forward filter starts: at rest, or from the steady state of the first sample.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Start {
    #[default]
    Rest,
    SteadyState,
}

/// Samples past the ends of a window (scipy names: `constant` 0, `odd`, `reflect`, `nearest`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Edge {
    Zeros,
    Odd,
    Reflect,
    Nearest,
}

/// Compression of Zarr chunks: `{"codec": "zstd", "level": 3}`, `{"codec": "blosc_lz4", "level":
/// 5}` (LZ4 after a byte shuffle; faster, usually a little larger) or `{"codec": "none"}`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "codec", rename_all = "snake_case", deny_unknown_fields)]
pub enum Compression {
    None,
    Zstd {
        #[serde(default = "default_zstd_level")]
        level: i32,
    },
    BloscLz4 {
        #[serde(default = "default_blosc_level")]
        level: u8,
    },
}

/// Default zstd level of [`Compression::Zstd`].
pub const DEFAULT_ZSTD_LEVEL: i32 = 3;
/// Default LZ4 level of [`Compression::BloscLz4`] (blosc's 0–9).
pub const DEFAULT_BLOSC_LEVEL: u8 = 5;

fn default_zstd_level() -> i32 {
    DEFAULT_ZSTD_LEVEL
}
fn default_blosc_level() -> u8 {
    DEFAULT_BLOSC_LEVEL
}

impl From<Compression> for dspk::io::ZarrCompression {
    fn from(c: Compression) -> Self {
        match c {
            Compression::None => dspk::io::ZarrCompression::None,
            Compression::Zstd { level } => dspk::io::ZarrCompression::Zstd { level },
            Compression::BloscLz4 { level } => dspk::io::ZarrCompression::BloscLz4 { level },
        }
    }
}

/// How the executor runs the chain.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Execution {
    #[serde(default)]
    pub mode: ExecMode,
    /// Samples per channel processed per window.
    #[serde(default = "default_chunk_samples")]
    pub chunk_samples: usize,
    /// `wgpu`, `cuda`, `hip`, `cpu`; default: `DSPK_RUNTIME`, else the first compiled in.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub runtime: Option<String>,
    #[serde(default)]
    pub upload: Upload,
}

/// What crosses to the device. `stored`: the recording's stored integers, scaled on the device
/// (int16 moves half the bytes of float32). `scaled`: float32 values scaled on the host. `auto`:
/// `stored` for integer recordings, `scaled` otherwise (float32 is the same either way; float64 is
/// scaled on the host).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Upload {
    #[default]
    Auto,
    Stored,
    Scaled,
}

impl Default for Execution {
    fn default() -> Self {
        Self {
            mode: ExecMode::default(),
            chunk_samples: DEFAULT_CHUNK_SAMPLES,
            runtime: None,
            upload: Upload::default(),
        }
    }
}

/// `stream`: windows in order, filter state carried (exact; forward filters, point-wise and
/// spatial stages only). `windows`: each window on its own with halos of the chain's settling
/// (zero-phase filters, stencil stages). `auto`: `stream` when the chain allows it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ExecMode {
    #[default]
    Auto,
    Stream,
    Windows,
}

fn default_order() -> usize {
    DEFAULT_BUTTERWORTH_ORDER
}
fn default_chunk_samples() -> usize {
    DEFAULT_CHUNK_SAMPLES
}

/// Seconds a `whiten` node fits on, by default.
pub const WHITEN_DEFAULT_FIT_S: f64 = 10.0;
/// Chunks those seconds are split into, by default.
pub const WHITEN_DEFAULT_CHUNKS: usize = 5;

fn default_whiten_epsilon() -> f32 {
    dspk_ops::spatial::DEFAULT_WHITENING_EPSILON
}
fn default_whiten_fit_s() -> f64 {
    WHITEN_DEFAULT_FIT_S
}
fn default_whiten_chunks() -> usize {
    WHITEN_DEFAULT_CHUNKS
}

fn default_resample_beta() -> f64 {
    match RESAMPLE_POLY_WINDOW {
        FirWindow::Kaiser { beta } => beta,
        FirWindow::Hamming => unreachable!("resample_poly's default window is Kaiser"),
    }
}
fn default_channel_base() -> usize {
    dspk_ops::base::recording::DEFAULT_CHANNEL_BASE
}
fn default_resample_edge() -> Edge {
    Edge::from(RESAMPLE_POLY_DEFAULT_EDGE)
}
fn default_fir_edge() -> Edge {
    Edge::from(FIR_DEFAULT_EDGE)
}
fn default_gaussian_edge() -> Edge {
    Edge::from(GAUSSIAN_DEFAULT_EDGE)
}
fn default_median_edge() -> Edge {
    Edge::from(MEDIAN_DEFAULT_EDGE)
}
fn default_teager_kaiser_edge() -> Edge {
    Edge::from(TEAGER_KAISER_DEFAULT_EDGE)
}

impl From<EdgeMode> for Edge {
    fn from(edge: EdgeMode) -> Self {
        match edge {
            EdgeMode::Zeros => Edge::Zeros,
            EdgeMode::Odd => Edge::Odd,
            EdgeMode::Reflect => Edge::Reflect,
            EdgeMode::Nearest => Edge::Nearest,
        }
    }
}

impl From<Edge> for EdgeMode {
    fn from(edge: Edge) -> Self {
        match edge {
            Edge::Zeros => EdgeMode::Zeros,
            Edge::Odd => EdgeMode::Odd,
            Edge::Reflect => EdgeMode::Reflect,
            Edge::Nearest => EdgeMode::Nearest,
        }
    }
}

impl From<Mode> for FilterMode {
    fn from(mode: Mode) -> Self {
        match mode {
            Mode::ForwardBackward => FilterMode::ForwardBackward,
            Mode::Forward => FilterMode::Forward,
        }
    }
}

impl From<Start> for FilterStart {
    fn from(start: Start) -> Self {
        match start {
            Start::Rest => FilterStart::Rest,
            Start::SteadyState => FilterStart::SteadyState,
        }
    }
}

mod resolve;
pub use resolve::Chain;
