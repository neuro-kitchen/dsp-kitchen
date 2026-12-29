//! Host dispatch of the SOS cascade kernel: forward, forward-backward (zero phase) and stateful
//! streaming passes over `[channels, samples]` device buffers.

use std::collections::HashMap;
use std::marker::PhantomData;
use std::sync::{Arc, Mutex};

use crate::base::compute::tune::{size_class, tune_id};
use crate::base::compute::{LaunchGeometry, vector_width, vector_widths};
use cubecl::prelude::*;
use cubecl::server::Handle;
use cubecl::tune::{LocalTuner, Tunable, TunableSet, local_tuner};

use super::kernels::sos::{coeffs_len, sos_block_kernel, sos_block_scan_kernel, sos_block_vector_kernel};
use super::transition::{kernel_coeffs, transition_power};
use crate::core::{DspFloat, Scratch, buffer, cast, cast_all, layout};
use crate::filter::design::{FilterMode, FilterSpec, FilterStart, OpsError, Sos};

/// Numbers of time blocks the autotuner tries per pass. One block is a single sequential walk per
/// channel; more blocks give more parallel units at the cost of a second pass over the data. The
/// fastest depends on the device and problem size, so it is measured (see
/// [`crate::base::compute::tune`]).
const BLOCK_COUNT_CANDIDATES: [usize; 5] = [1, 4, 16, 64, 256];

/// Fewest time blocks of a pass while tuned choices are pinned
/// ([`crate::base::compute::pin_tuned_choices`]); see [`pinned_block_count`].
pub const PINNED_BLOCK_COUNT: usize = 16;

/// Parallel walks (channels × time blocks) a pinned pass aims for: enough to keep a GPU busy
/// when a recording has few channels.
pub const PINNED_PARALLEL_WALKS: usize = 2048;

/// Time blocks of a pinned pass over `channels` channels: the smallest of the tuned candidates
/// ([`BLOCK_COUNT_CANDIDATES`], at least [`PINNED_BLOCK_COUNT`]) giving [`PINNED_PARALLEL_WALKS`]
/// walks, else the largest. With channel-major order the result depends only on the channel count
/// and the signal length, not on the device's timings (2 channels: 256 blocks; 384: 16).
pub fn pinned_block_count(channels: usize) -> usize {
    let want = PINNED_PARALLEL_WALKS.div_ceil(channels.max(1));
    BLOCK_COUNT_CANDIDATES
        .into_iter()
        .filter(|&b| b >= PINNED_BLOCK_COUNT)
        .find(|&b| b >= want)
        .unwrap_or(BLOCK_COUNT_CANDIDATES[BLOCK_COUNT_CANDIDATES.len() - 1])
}

/// Longest pass (steps) the autotuner benchmarks: longer passes are timed on their first
/// `TUNE_MAX_STEPS` steps and share one tuning result. A pass's cost per step does not change past
/// this length, while benchmarking every candidate (a single sequential block among them) on a
/// window of minutes took over a minute per new length.
pub const TUNE_MAX_STEPS: usize = 1 << 20;

/// Memory order a pass runs in. Channel-major rows are the buffers' own order; time-major runs on a
/// transposed copy so the units of a plane (consecutive channels) read and write consecutive
/// addresses, at the cost of two transposes. Which is faster depends on the device; the autotuner
/// tries them all. Every layout gives the same output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PassLayout {
    ChannelMajor,
    TimeMajor,
    /// Time-major with `width` consecutive channels per unit (`Vector<F, width>`, their recursions
    /// in lockstep; SIMD on the CPU runtime). Runs the widest width up to `width` that the runtime
    /// offers (else `TimeMajor`). A channel count it does not divide (385) is padded with zero
    /// channels in the time-major scratch buffers, up to a multiple of the width; their results are
    /// dropped, and every real channel is bit-identical to `TimeMajor`.
    TimeMajorVectorized {
        width: usize,
    },
}

/// Device buffers a filter reuses across passes: block start states and time-major staging. Kept per
/// thread (CubeCL gives each thread its own stream), so clones running on several threads never share
/// a buffer.
#[derive(Debug, Default)]
struct PassWorkspace {
    slots: Scratch,
    input_t: Scratch,
    output_t: Scratch,
    /// Time-major output `[ext, lanes]` held in place between the forward and backward passes of
    /// [`FilterMode::ForwardBackward`] so no intermediate host/channel-major transpose runs.
    forward_t: Scratch,
    forward_t_lanes: Option<usize>,
    /// Filter state for padded channel lanes (`TimeMajorVectorized` on a channel count the width
    /// does not divide).
    state_padded: Scratch,
}

/// A designed filter uploaded to the device in element type `F`, ready to run on any chunk.
///
/// Passes follow scipy: [`FilterMode::Forward`] starts per [`FilterStart`] (default at rest, as
/// `sosfilt`), [`FilterMode::ForwardBackward`] odd-pads both edges and starts each pass from the
/// steady state of its first sample (`sosfiltfilt`).
#[derive(Debug, Clone)]
pub struct DeviceFilter<F: DspFloat = f32> {
    sos: Sos,
    mode: FilterMode,
    start: FilterStart,
    settling: usize,
    /// Kernel coefficients (see [`coeffs_len`]) after rounding to `F`, kept in f64 for the host-side
    /// transition matrices.
    coeffs_host: Vec<f64>,
    coeffs: Handle,
    /// Uploaded `Aᴸ − I` per block length `L`.
    transitions: Arc<Mutex<HashMap<usize, Handle>>>,
    /// Fixed block length instead of the autotuned one (`usize::MAX` = one block).
    block_len: Option<usize>,
    /// Fixed memory order instead of the autotuned one.
    layout: Option<PassLayout>,
    workspace: Arc<Mutex<HashMap<std::thread::ThreadId, PassWorkspace>>>,
    _float: PhantomData<F>,
}

impl<F: DspFloat> DeviceFilter<F> {
    /// Designs `spec` for `sample_rate` Hz and uploads its coefficients.
    ///
    /// # Errors
    ///
    /// As [`FilterSpec::design`].
    pub fn new(client: &Client, spec: &FilterSpec, sample_rate: f64) -> Result<Self, OpsError> {
        let sos = spec.design(sample_rate)?;
        Ok(Self::from_sos(client, sos, spec.mode).with_start(spec.start))
    }

    /// Uploads already designed sections (forward passes start at rest; see [`Self::with_start`]).
    pub fn from_sos(client: &Client, sos: Sos, mode: FilterMode) -> Self {
        let settling = sos.settling_samples(crate::filter::design::DEFAULT_SETTLING_TOLERANCE);
        let coeffs_host = kernel_coeffs::<F>(&sos);
        let coeffs = buffer::upload(client, &cast_all::<F>(&coeffs_host));
        Self {
            sos,
            mode,
            start: FilterStart::default(),
            settling,
            coeffs_host,
            coeffs,
            transitions: Arc::default(),
            block_len: None,
            layout: None,
            workspace: Arc::default(),
            _float: PhantomData,
        }
    }

    /// Where forward passes start.
    pub fn with_start(mut self, start: FilterStart) -> Self {
        self.start = start;
        self
    }

    /// Runs every pass with time blocks of `block_len` steps (`usize::MAX` for one block) instead
    /// of the autotuned length. Results are the same up to rounding; for tests and benchmarks.
    pub fn with_block_len(mut self, block_len: usize) -> Self {
        self.block_len = Some(block_len.max(1));
        self
    }

    /// Runs every pass in `layout` instead of the autotuned one (for tests and benchmarks).
    pub fn with_layout(mut self, layout: PassLayout) -> Self {
        self.layout = Some(layout);
        self
    }

    pub fn sos(&self) -> &Sos {
        &self.sos
    }

    pub fn mode(&self) -> FilterMode {
        self.mode
    }

    pub fn n_sections(&self) -> usize {
        self.sos.len()
    }

    /// Settling of one pass in samples; forward-backward needs it on both sides.
    pub fn settling_samples(&self) -> usize {
        self.settling
    }

    /// Values of state per channel (`n_sections · 2` integrator states plus the offset).
    pub fn state_len(&self) -> usize {
        self.n_sections() * 2 + 1
    }

    /// Values of scratch needed by [`Self::apply`] for `channels × samples`
    /// (forward-backward keeps the odd-padded forward pass).
    pub fn scratch_len(&self, channels: usize, samples: usize) -> usize {
        match self.mode {
            FilterMode::Forward => 0,
            FilterMode::ForwardBackward => channels * (samples + 2 * self.edge_pad(samples)),
        }
    }

    /// Odd-reflection padding used at the chunk edges: the settling length, limited by the chunk.
    fn edge_pad(&self, samples: usize) -> usize {
        self.settling.min(samples.saturating_sub(1))
    }

    /// Filters an independent chunk (no carried state). Forward passes start per [`FilterStart`];
    /// forward-backward odd-pads both edges and starts each pass from the steady state of its first
    /// sample. `state` must hold `channels · state_len()` values, `scratch` at least `scratch_len()`.
    #[allow(clippy::too_many_arguments)]
    pub fn apply(
        &self,
        client: &Client,
        input: &Handle,
        output: &Handle,
        scratch: &Handle,
        state: &Handle,
        channels: usize,
        samples: usize,
    ) {
        if channels == 0 || samples == 0 {
            return;
        }
        // A short buffer would not fail on the device (writes past its end are dropped): check here
        self.check_buffer("state", state, channels * self.state_len());
        self.check_buffer("scratch", scratch, self.scratch_len(channels, samples));
        let pass = |input: &Handle, output: &Handle, in_len, pad, out_start, out_len, reverse, rest, role| Pass {
            input: input.clone(),
            output: output.clone(),
            state: state.clone(),
            channels,
            in_len,
            pad,
            out_start,
            out_len,
            reverse,
            carry: false,
            rest,
            role,
        };
        let rest = self.start == FilterStart::Rest;
        match self.mode {
            FilterMode::Forward => {
                self.run(client, pass(input, output, samples, 0, 0, samples, false, rest, PassRole::Single))
            }
            FilterMode::ForwardBackward => {
                let pad = self.edge_pad(samples);
                let ext = samples + 2 * pad;
                self.run(
                    client,
                    pass(input, scratch, samples, pad, 0, ext, false, false, PassRole::ForwardOfZeroPhase),
                );
                self.run(
                    client,
                    pass(scratch, output, ext, 0, pad, samples, true, false, PassRole::BackwardOfZeroPhase),
                );
            }
        }
    }

    /// Filters the next chunk of a continuous stream, continuing from `state` (forward only).
    /// `first` starts the stream per [`FilterStart`] instead.
    ///
    /// # Errors
    ///
    /// [`OpsError::ForwardBackwardOnLiveStream`] when the filter is zero-phase.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_stateful(
        &self,
        client: &Client,
        input: &Handle,
        output: &Handle,
        state: &Handle,
        channels: usize,
        samples: usize,
        first: bool,
    ) -> Result<(), OpsError> {
        if self.mode != FilterMode::Forward {
            return Err(OpsError::ForwardBackwardOnLiveStream);
        }
        if channels > 0 && samples > 0 {
            self.check_buffer("state", state, channels * self.state_len());
            let pass = Pass {
                input: input.clone(),
                output: output.clone(),
                state: state.clone(),
                channels,
                in_len: samples,
                pad: 0,
                out_start: 0,
                out_len: samples,
                reverse: false,
                carry: !first,
                rest: first && self.start == FilterStart::Rest,
                role: PassRole::Single,
            };
            self.run(client, pass);
        }
        Ok(())
    }

    /// Panics with `name` when `handle` holds fewer than `len` values of `F`.
    fn check_buffer(&self, name: &str, handle: &Handle, len: usize) {
        let need = (len * size_of::<F>()) as u64;
        assert!(
            handle.size_in_used() >= need,
            "{name} buffer holds {} bytes, the filter needs {need}",
            handle.size_in_used()
        );
    }

    fn run(&self, client: &Client, pass: Pass) {
        let inputs = PassInputs { client: client.clone(), filter: self.clone(), pass };
        match (self.block_len, self.layout) {
            // Block splits round differently: pinned runs use a fixed split
            (None, None) if crate::base::compute::tuned_choices_pinned() => {
                inputs.run(inputs.steps().div_ceil(pinned_block_count(inputs.pass.channels)), PassLayout::ChannelMajor)
            }
            (None, None) => tuned_pass(inputs),
            (len, layout) => inputs.run(len.unwrap_or(usize::MAX), layout.unwrap_or(PassLayout::ChannelMajor)),
        }
    }

    /// `Aᴸ − I` of the cascade (zero-input state transition over `block_len` steps) on the device.
    fn transition(&self, client: &Client, block_len: usize) -> Handle {
        let mut cache = self.transitions.lock().expect("transition cache");
        cache
            .entry(block_len)
            .or_insert_with(|| {
                let power = transition_power(&self.coeffs_host, self.n_sections(), block_len);
                buffer::upload(client, &cast_all::<F>(&power))
            })
            .clone()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PassRole {
    Single,
    ForwardOfZeroPhase,
    BackwardOfZeroPhase,
}

/// Geometry and flags of one pass.
#[derive(Clone)]
struct Pass {
    input: Handle,
    output: Handle,
    state: Handle,
    channels: usize,
    in_len: usize,
    pad: usize,
    out_start: usize,
    out_len: usize,
    reverse: bool,
    carry: bool,
    rest: bool,
    role: PassRole,
}

/// One pass of a [`DeviceFilter`] (cloned per autotune candidate).
#[derive(Clone)]
struct PassInputs<F: DspFloat> {
    client: Client,
    filter: DeviceFilter<F>,
    pass: Pass,
}

/// How a pass is divided: its memory order, channel lanes and time blocks.
struct PassSplit {
    time_major: bool,
    /// Channels per unit of the vectorized kernel.
    vector: Option<usize>,
    /// Channel lanes of the buffers the kernel sees: the channel count, rounded up to the vector
    /// width (zero channels pad the last group; only the real channels are copied back).
    lanes: usize,
    block_len: usize,
    blocks: usize,
}

/// What the kernels of a pass read and write.
struct PassBuffers {
    input: Handle,
    output: Handle,
    state: Handle,
    /// Block start states.
    slots: Handle,
    /// (channel, time) strides of the input and the output.
    in_strides: (usize, usize),
    out_strides: (usize, usize),
}

impl<F: DspFloat> PassInputs<F> {
    fn steps(&self) -> usize {
        self.pass.in_len + 2 * self.pass.pad
    }

    /// Runs the pass with time blocks of `block_len` steps in `layout`.
    fn run(&self, block_len: usize, layout: PassLayout) {
        let split = self.split(block_len, layout);
        let mut workspaces = self.filter.workspace.lock().expect("filter workspace");
        let ws = workspaces.entry(std::thread::current().id()).or_default();
        let buffers = self.prepare(ws, &split);
        if split.blocks > 1 {
            self.launch_phase(&buffers, &split, 0, split.blocks - 1);
            self.launch_scan(&buffers, &split);
        }
        self.launch_phase(&buffers, &split, 1, split.blocks);
        self.write_back(ws, &buffers, &split);
    }

    fn split(&self, block_len: usize, layout: PassLayout) -> PassSplit {
        let channels = self.pass.channels;
        let vector = match layout {
            PassLayout::TimeMajorVectorized { width } => vector_width::<F>(&self.client, width),
            _ => None,
        };
        let steps = self.steps();
        let block_len = block_len.clamp(1, steps.max(1));
        PassSplit {
            time_major: layout != PassLayout::ChannelMajor,
            vector,
            lanes: vector.map_or(channels, |w| channels.next_multiple_of(w)),
            block_len,
            blocks: steps.div_ceil(block_len).max(1),
        }
    }

    /// The buffers the kernel reads and writes: the pass's own, or time-major (and padded) copies.
    fn prepare(&self, ws: &mut PassWorkspace, split: &PassSplit) -> PassBuffers {
        let (client, p) = (&self.client, &self.pass);
        let (lanes, padded) = (split.lanes, split.lanes > p.channels);
        let state_len = self.filter.state_len();
        let slots = ws.slots.get::<F>(client, lanes * split.blocks * state_len);
        let prev_forward_lanes = match p.role {
            PassRole::BackwardOfZeroPhase => ws.forward_t_lanes.take(),
            PassRole::ForwardOfZeroPhase => {
                ws.forward_t_lanes = None;
                None
            }
            PassRole::Single => None,
        };
        let reuse_forward_t =
            split.time_major && p.role == PassRole::BackwardOfZeroPhase && prev_forward_lanes == Some(lanes);
        if let (false, Some(prev_lanes)) = (reuse_forward_t, prev_forward_lanes) {
            let forward_t = ws.forward_t.get::<F>(client, prev_lanes * p.in_len);
            layout::transpose_strided::<F>(client, &forward_t, &p.input, p.in_len, p.channels, prev_lanes, p.in_len);
        }
        // Buffers the kernel reads and writes, and their (channel, time) strides
        let (input, output, in_strides, out_strides) = match split.time_major {
            false => (p.input.clone(), p.output.clone(), (p.in_len, 1), (p.out_len, 1)),
            true => {
                let input_t = if reuse_forward_t {
                    ws.forward_t.get::<F>(client, lanes * p.in_len)
                } else {
                    let input_t = ws.input_t.get::<F>(client, lanes * p.in_len);
                    if padded {
                        buffer::fill::<F>(client, &input_t, lanes * p.in_len, cast::<F>(0.0));
                    }
                    layout::transpose_strided::<F>(client, &p.input, &input_t, p.channels, p.in_len, p.in_len, lanes);
                    input_t
                };
                let output_t = if p.role == PassRole::ForwardOfZeroPhase {
                    ws.forward_t.get::<F>(client, lanes * p.out_len)
                } else {
                    ws.output_t.get::<F>(client, lanes * p.out_len)
                };
                (input_t, output_t, (1, lanes), (1, lanes))
            }
        };
        let state = match padded {
            false => p.state.clone(),
            true => {
                let state = ws.state_padded.get::<F>(client, lanes * state_len);
                buffer::fill::<F>(client, &state, lanes * state_len, cast::<F>(0.0));
                buffer::copy::<F>(client, &p.state, &state, p.channels * state_len);
                state
            }
        };
        PassBuffers { input, output, state, slots, in_strides, out_strides }
    }

    /// Runs `phase` of the block kernel over the first `active` blocks. The phase is a compile-time
    /// kernel parameter: each is its own specialised kernel.
    fn launch_phase(&self, b: &PassBuffers, split: &PassSplit, phase: u32, active: usize) {
        let (client, f, p) = (&self.client, &self.filter, &self.pass);
        let (n, lanes) = (f.n_sections(), split.lanes);
        let (state_len, slots_len) = (lanes * f.state_len(), (lanes * split.blocks * f.state_len()).max(1));
        // SAFETY: input and output hold `lanes` rows of `in_len` and `out_len` values, the state
        // and the slots `state_len` and `slots_len`
        let (input, output, coeffs, state, slots) = unsafe {
            (
                BufferArg::from_raw_parts(b.input.clone(), lanes * p.in_len),
                BufferArg::from_raw_parts(b.output.clone(), lanes * p.out_len),
                BufferArg::from_raw_parts(f.coeffs.clone(), coeffs_len(n)),
                BufferArg::from_raw_parts(b.state.clone(), state_len),
                BufferArg::from_raw_parts(b.slots.clone(), slots_len),
            )
        };
        if let Some(width) = split.vector {
            let groups = lanes / width;
            let geom = LaunchGeometry::elementwise(client, groups * active);
            return sos_block_vector_kernel::launch::<F>(
                client,
                geom.cube_count,
                geom.cube_dim,
                width,
                input,
                output,
                coeffs,
                state,
                slots,
                groups as u32,
                p.in_len as u32,
                p.pad as u32,
                p.out_start as u32,
                p.out_len as u32,
                p.reverse as u32,
                p.carry as u32,
                p.rest as u32,
                split.block_len as u32,
                split.blocks as u32,
                phase,
                n,
            );
        }
        let geom = LaunchGeometry::elementwise(client, lanes * active);
        sos_block_kernel::launch::<F>(
            client,
            geom.cube_count,
            geom.cube_dim,
            input,
            output,
            coeffs,
            state,
            slots,
            lanes as u32,
            p.in_len as u32,
            p.pad as u32,
            p.out_start as u32,
            p.out_len as u32,
            b.in_strides.0 as u32,
            b.in_strides.1 as u32,
            b.out_strides.0 as u32,
            b.out_strides.1 as u32,
            p.reverse as u32,
            p.carry as u32,
            p.rest as u32,
            split.block_len as u32,
            split.blocks as u32,
            phase,
            n,
        );
    }

    /// Chains the blocks' end states into each block's start state.
    fn launch_scan(&self, b: &PassBuffers, split: &PassSplit) {
        let (client, f, n) = (&self.client, &self.filter, self.filter.n_sections());
        let transition = f.transition(client, split.block_len);
        let geom = LaunchGeometry::per_channel(client, split.lanes);
        // SAFETY: the slots hold every lane's and block's state, `transition` `[2n][2n]` values
        unsafe {
            sos_block_scan_kernel::launch::<F>(
                client,
                geom.cube_count,
                geom.cube_dim,
                BufferArg::from_raw_parts(b.slots.clone(), split.lanes * split.blocks * f.state_len()),
                BufferArg::from_raw_parts(transition, (2 * n) * (2 * n)),
                split.lanes as u32,
                split.blocks as u32,
                n,
            );
        }
    }

    /// Copies the results out of the time-major and padded buffers (a zero-phase forward pass
    /// leaves its output there for the backward one).
    fn write_back(&self, ws: &mut PassWorkspace, b: &PassBuffers, split: &PassSplit) {
        let (client, p, lanes) = (&self.client, &self.pass, split.lanes);
        if split.time_major {
            if p.role == PassRole::ForwardOfZeroPhase {
                ws.forward_t_lanes = Some(lanes);
            } else {
                layout::transpose_strided::<F>(client, &b.output, &p.output, p.out_len, p.channels, lanes, p.out_len);
            }
        }
        if lanes > p.channels {
            buffer::copy::<F>(client, &b.state, &p.state, p.channels * self.filter.state_len());
        }
    }
}

/// [`PassInputs::run`] with the block length and memory order CubeCL's autotuner found fastest for
/// this device, element type, filter order and problem size. Benchmarks write to scratch output and
/// state buffers.
fn tuned_pass<F: DspFloat>(inputs: PassInputs<F>) {
    static TUNER: LocalTuner<String, String> = local_tuner!("sos-blocks-v3");
    let client = inputs.client.clone();
    let id = tune_id(&client);
    let widths = vector_widths::<F>(&client);
    let set = TUNER.init(&id, move || {
        // `a`: the power of two dividing the channel count (up to 16): which widths need padded lanes
        let key = |p: &PassInputs<F>| {
            format!(
                "{}-n{}-c{}-t{}-a{}",
                F::type_name(),
                p.filter.n_sections(),
                size_class(p.pass.channels),
                size_class(p.steps().min(TUNE_MAX_STEPS)),
                p.pass.channels.trailing_zeros().min(4)
            )
        };
        let scratch = |_: &String, p: &PassInputs<F>| {
            let mut pass = p.pass.clone();
            pass.role = PassRole::Single;
            // Benchmarks run on at most `TUNE_MAX_STEPS` steps (rows read at the shorter stride
            // stay inside the input; the values do not change the timing)
            if p.steps() > TUNE_MAX_STEPS {
                pass.pad = pass.pad.min(TUNE_MAX_STEPS / 4);
                pass.in_len = pass.in_len.min(TUNE_MAX_STEPS - 2 * pass.pad);
                pass.pad = pass.pad.min(pass.in_len.saturating_sub(1));
                let total = pass.in_len + 2 * pass.pad;
                pass.out_start = pass.out_start.min(total.saturating_sub(1));
                pass.out_len = pass.out_len.min(total - pass.out_start).max(1);
            }
            pass.output = buffer::empty::<F>(&p.client, pass.channels * pass.out_len);
            pass.state = buffer::zeros::<F>(&p.client, pass.channels * p.filter.state_len());
            PassInputs { client: p.client.clone(), filter: p.filter.clone(), pass }
        };
        let set: TunableSet<String, PassInputs<F>, ()> = TunableSet::new(key, scratch);
        let layouts = [PassLayout::ChannelMajor, PassLayout::TimeMajor]
            .into_iter()
            .chain(widths.iter().map(|&width| PassLayout::TimeMajorVectorized { width }));
        let candidates =
            layouts.flat_map(|layout| BLOCK_COUNT_CANDIDATES.into_iter().map(move |blocks| (layout, blocks)));
        candidates.fold(set, |set, (layout, blocks)| {
            set.with(Tunable::new(&format!("{layout:?}-blocks{blocks}"), move |p: PassInputs<F>| {
                p.run(p.steps().div_ceil(blocks), layout);
                Ok::<_, String>(())
            }))
        })
    });
    TUNER.execute(&id, &client, set, inputs)
}

/// One-shot filtering of a `[channels, samples]` buffer sampled at `sample_rate` Hz (independent
/// chunk semantics): data first, then the sample rate, then the filter, like every `execute_*`.
///
/// # Errors
///
/// As [`FilterSpec::design`].
#[allow(clippy::too_many_arguments)]
pub fn execute_filter<F: DspFloat>(
    client: &Client,
    input: &Handle,
    output: &Handle,
    channels: usize,
    samples: usize,
    sample_rate: f64,
    spec: &FilterSpec,
) -> Result<(), OpsError> {
    let filter = DeviceFilter::<F>::new(client, spec, sample_rate)?;
    let scratch = buffer::empty::<F>(client, filter.scratch_len(channels, samples));
    let state = buffer::empty::<F>(client, channels * filter.state_len());
    filter.apply(client, input, output, &scratch, &state, channels, samples);
    Ok(())
}
