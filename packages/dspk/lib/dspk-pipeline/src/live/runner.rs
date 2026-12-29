//! A checked chain run block after block ([`LiveRunner`]).

use dspk_ops::base::{ComputeTarget, DspError, DspResult};
use dspk_ops::core::buffer;
use dspk_ops::crossings::{CrossingEvent, CrossingOptions, CrossingTracker};
use dspk_ops::stages::ChainWorkspace;
use dspk_ops::{Stage, StageChain};

use super::{LiveChain, LiveTapKind, StepTimes};
use crate::chain::stencil_halo;

/// One tap's output for one block.
#[derive(Debug, Clone, PartialEq)]
pub enum TapOutput {
    /// Channel-major `channels × samples` values.
    Samples { tap: usize, first_sample: u64, samples: usize, channels: usize, values: Vec<f32> },
    /// The events that ended in this block (sample indices of the run).
    Events { tap: usize, events: Vec<CrossingEvent> },
}

/// How a segment's stages run.
enum SegmentKind {
    /// Stages that carry their own state or need none, on the device as one stateful workspace.
    Stateful(Option<ChainWorkspace<f32>>),
    /// One stage that reads `before` samples before and `after` after each one (FIR, median,
    /// Teager–Kaiser, Gaussian smoothing): run on the carried input (`history`, channel-major
    /// `channels × (before + after)`) followed by the block; its output is `after` samples late.
    Stencil { workspace: ChainWorkspace<f32>, before: usize, after: usize, history: Vec<f32> },
}

/// Stages up to a tap.
struct Segment {
    kind: SegmentKind,
    /// The sample tap at its end (index into the chain's taps).
    tap: Option<usize>,
    /// The node of its last stage (a tap on that node attaches here).
    node: String,
    /// Samples its output lags the chain's input, counting the stencils before it.
    delay: u64,
}

/// Runs a [`LiveChain`] block after block: the filters carry their state, stencils carry the
/// samples they need from earlier blocks (their output comes later by their look-ahead, which
/// each tap's frames account for), each tap's output is read back once per block, the rest stays
/// on the device.
pub struct LiveRunner {
    chain: LiveChain,
    client: cubecl::prelude::Client,
    segments: Vec<Segment>,
    tracker: Option<(usize, CrossingTracker, CrossingOptions)>,
    /// Samples the crossings' input lags the chain's input.
    tracker_delay: u64,
    /// Source channels' gain and offset (stored → unit).
    gains: Vec<f32>,
    offsets: Vec<f32>,
    format: dspk_ops::base::SampleFormat,
    source_channels: usize,
    block: usize,
    /// Each segment's time per block, then the crossings' (the last part).
    times: StepTimes,
}

impl LiveRunner {
    /// Prepares `chain` for a source of `gains.len()` channels stored as `format` at
    /// `sample_rate`, on `target`.
    pub fn new(
        chain: LiveChain,
        target: ComputeTarget,
        sample_rate: f64,
        format: dspk_ops::base::SampleFormat,
        gains: Vec<f32>,
        offsets: Vec<f32>,
    ) -> DspResult<Self> {
        let client = target.client().map_err(|e| DspError::ComputeError(e.to_string()))?;
        let channels = chain.input_channels.len();
        let block = ((chain.block_ms / 1000.0 * sample_rate).round() as usize).max(1);
        let config = |e: dspk_ops::OpsError| DspError::InvalidConfig(e.to_string());
        let mut segments: Vec<Segment> = Vec::new();
        let mut stages: Vec<Stage> = Vec::new();
        let mut delay = 0u64;
        let mut last_node = String::new();
        let close = |stages: &mut Vec<Stage>,
                     tap: Option<usize>,
                     node: &str,
                     delay: u64,
                     segments: &mut Vec<Segment>|
         -> DspResult<()> {
            let workspace = if stages.is_empty() {
                None
            } else {
                let pipeline = StageChain::with_stages(std::mem::take(stages));
                Some(
                    ChainWorkspace::new_stateful(client.clone(), pipeline, channels, block, sample_rate)
                        .map_err(config)?,
                )
            };
            segments.push(Segment { kind: SegmentKind::Stateful(workspace), tap, node: node.to_string(), delay });
            Ok(())
        };
        for step in &chain.steps {
            if let Some(stage) = &step.stage {
                if let Some((before, after)) = stencil_halo(stage) {
                    if !stages.is_empty() {
                        close(&mut stages, None, &last_node, delay, &mut segments)?;
                    }
                    let pipeline = StageChain::with_stages(vec![stage.clone()]);
                    let workspace =
                        ChainWorkspace::new(client.clone(), pipeline, channels, block + before + after, sample_rate)
                            .map_err(config)?;
                    delay += after as u64;
                    let history = vec![0.0; channels * (before + after)];
                    segments.push(Segment {
                        kind: SegmentKind::Stencil { workspace, before, after, history },
                        tap: None,
                        node: step.node.clone(),
                        delay,
                    });
                } else {
                    stages.push(stage.clone());
                }
            }
            last_node = step.node.clone();
            if let Some(tap) = chain.taps.iter().position(|t| t.node == step.node && t.kind == LiveTapKind::Samples) {
                match segments.last_mut() {
                    // The stencil just made is this node: its output is the tap
                    Some(seg) if stages.is_empty() && seg.node == step.node && seg.tap.is_none() => seg.tap = Some(tap),
                    _ => close(&mut stages, Some(tap), &step.node, delay, &mut segments)?,
                }
            }
        }
        if !stages.is_empty() {
            close(&mut stages, None, &last_node, delay, &mut segments)?;
        }
        let tracker = match &chain.crossings {
            Some((node, params)) => {
                let tap = chain.taps.iter().position(|t| &t.node == node).unwrap_or(usize::MAX);
                let options = params.options(sample_rate);
                Some((tap, CrossingTracker::new(channels, &options).map_err(config)?, options))
            }
            None => None,
        };
        let source_channels = gains.len();
        let times = StepTimes::new(
            segments.iter().map(|s| s.node.clone()).chain(chain.crossings.as_ref().map(|(node, _)| node.clone())),
        );
        Ok(Self {
            times,
            chain,
            client,
            segments,
            tracker,
            tracker_delay: delay,
            gains,
            offsets,
            format,
            source_channels,
            block,
        })
    }

    pub fn chain(&self) -> &LiveChain {
        &self.chain
    }

    /// Samples the chain's last output lags its input (the stencils' look-ahead).
    pub fn delay(&self) -> u64 {
        self.tracker_delay
    }

    /// Runs one block of zeros through the chain and forgets it: kernels are compiled and tuned,
    /// buffers allocated, before the first real block (which would otherwise wait for them).
    pub fn warm(&mut self) -> DspResult<()> {
        let zeros = vec![0u8; self.source_channels * self.block * self.format.bytes()];
        self.process(&zeros, self.block, 0)?;
        self.reset()
    }

    /// [`Self::warm`] with every buffer it makes kept apart from the device's pools (CubeCL's
    /// persistent allocations): a live chain's memory is reserved once, at the start of a run, so
    /// a release of the pools (a server giving its GPU back) or their fragmentation never touches
    /// it mid-session.
    pub fn warm_persistent(&mut self) -> DspResult<()> {
        let client = self.client.clone();
        client.memory_persistent_allocation(self, |me| me.warm())
    }

    /// Forgets every carried state: the next block starts as the first one.
    pub fn reset(&mut self) -> DspResult<()> {
        for seg in self.segments.iter_mut() {
            match &mut seg.kind {
                SegmentKind::Stateful(Some(ws)) => ws.reset(),
                SegmentKind::Stateful(None) => {}
                SegmentKind::Stencil { history, .. } => history.iter_mut().for_each(|v| *v = 0.0),
            }
        }
        if let Some((_, tracker, options)) = self.tracker.as_mut() {
            *tracker = CrossingTracker::new(self.chain.input_channels.len(), options)
                .map_err(|e| DspError::InvalidConfig(e.to_string()))?;
        }
        Ok(())
    }

    /// Each part's median and longest time per block (µs), over the last blocks: segments (fused
    /// steps, named by their last step), then the crossings.
    pub fn step_timings(&self) -> Vec<(String, u32, u32)> {
        self.times.summary()
    }

    /// Runs one block of the source (stored values, channel-major, every source channel) whose
    /// first sample is `first_sample`, and returns each tap's output. A tap after stencils starts
    /// its frames that many samples late (samples before the run's start are left out).
    pub fn process(&mut self, stored: &[u8], samples: usize, first_sample: u64) -> DspResult<Vec<TapOutput>> {
        let bytes = self.format.bytes();
        if stored.len() != self.source_channels * samples * bytes {
            return Err(DspError::ShapeMismatch {
                expected: vec![self.source_channels * samples * bytes],
                actual: vec![stored.len()],
            });
        }
        // The chain's channels, scaled, on the host (small blocks: one upload of f32)
        let channels = &self.chain.input_channels;
        let mut values = vec![0.0f32; channels.len() * samples];
        for (row, &c) in channels.iter().enumerate() {
            let src = &stored[c * samples * bytes..(c + 1) * samples * bytes];
            self.format.decode(src, &mut values[row * samples..(row + 1) * samples], self.gains[c], self.offsets[c]);
        }
        let n = channels.len();
        let mut outputs = Vec::new();
        let mut host = Some(values);
        let mut handle = None;
        let client = self.client.clone();
        let to_host = |handle: &mut Option<cubecl::server::Handle>, host: &mut Option<Vec<f32>>| -> Vec<f32> {
            match (handle.take(), host.take()) {
                (Some(h), _) => buffer::download_prefix::<f32>(&client, h, n * samples),
                (None, Some(v)) => v,
                (None, None) => unreachable!("a block always has an input"),
            }
        };
        for (part, seg) in self.segments.iter_mut().enumerate() {
            let began = std::time::Instant::now();
            match &mut seg.kind {
                SegmentKind::Stateful(Some(ws)) => {
                    let out = match (handle.take(), host.take()) {
                        (Some(h), _) => ws.process_handle(&h, samples),
                        (None, Some(v)) => ws.process_owned_chunk_in_vram(v, samples),
                        (None, None) => unreachable!("a block always has an input"),
                    };
                    handle = Some(out);
                }
                SegmentKind::Stateful(None) => {}
                SegmentKind::Stencil { workspace, before, after, history } => {
                    let input = to_host(&mut handle, &mut host);
                    let h = *before + *after;
                    let len = h + samples;
                    let mut buf = vec![0.0f32; n * len];
                    for c in 0..n {
                        buf[c * len..c * len + h].copy_from_slice(&history[c * h..(c + 1) * h]);
                        buf[c * len + h..(c + 1) * len].copy_from_slice(&input[c * samples..(c + 1) * samples]);
                    }
                    let mut out = vec![0.0f32; n * len];
                    workspace.process_chunk(&buf, len, &mut out);
                    // Output for the input `after` samples earlier: columns `before .. before + samples`
                    let mut result = vec![0.0f32; n * samples];
                    for c in 0..n {
                        result[c * samples..(c + 1) * samples]
                            .copy_from_slice(&out[c * len + *before..c * len + *before + samples]);
                        // The last `h` input samples are the next block's history
                        history[c * h..(c + 1) * h].copy_from_slice(&buf[(c + 1) * len - h..(c + 1) * len]);
                    }
                    host = Some(result);
                }
            }
            if let Some(tap) = seg.tap {
                let values = match (&handle, &host) {
                    (Some(h), _) => buffer::download_prefix::<f32>(&self.client, h.clone(), n * samples),
                    (None, Some(v)) => v.clone(),
                    (None, None) => unreachable!(),
                };
                if let Some((first, samples, values)) = trim_delayed(values, n, samples, first_sample, seg.delay) {
                    outputs.push(TapOutput::Samples { tap, first_sample: first, samples, channels: n, values });
                }
            }
            self.times.record(part, began.elapsed());
        }
        let parts = self.segments.len();
        if let Some((tap, tracker, _)) = self.tracker.as_mut() {
            let began = std::time::Instant::now();
            let values = to_host(&mut handle, &mut host);
            if let Some((first, kept, values)) = trim_delayed(values, n, samples, first_sample, self.tracker_delay) {
                tracker.push_host_window(&values, kept, 0..kept, first);
            }
            let events = tracker.take_events();
            if *tap != usize::MAX {
                outputs.push(TapOutput::Events { tap: *tap, events });
            }
            self.times.record(parts, began.elapsed());
        }
        Ok(outputs)
    }
}

/// A block's output `delay` samples late: its first sample, and the samples from the run's start
/// on (`None` when all of it is before the start).
fn trim_delayed(
    values: Vec<f32>,
    channels: usize,
    samples: usize,
    first_sample: u64,
    delay: u64,
) -> Option<(u64, usize, Vec<f32>)> {
    let cut = delay.saturating_sub(first_sample).min(samples as u64) as usize;
    let kept = samples - cut;
    if kept == 0 {
        return None;
    }
    let first = (first_sample + cut as u64) - delay;
    if cut == 0 {
        return Some((first, kept, values));
    }
    let mut out = Vec::with_capacity(channels * kept);
    for c in 0..channels {
        out.extend_from_slice(&values[c * samples + cut..(c + 1) * samples]);
    }
    Some((first, kept, out))
}

#[cfg(test)]
mod tests {
    use super::super::check_live;
    use super::*;

    fn spec(nodes: &str, edges: &str) -> String {
        format!(r#"{{"dspk_pipeline": 1, "nodes": {{{nodes}}}, "edges": [{edges}], "live": {{"block_ms": 5}}}}"#)
    }

    /// Runs `chain` over `signal` (`channels × total`, f32 stored, gain 1) in blocks of `block`,
    /// and returns the tap's output and the sample its first value belongs to.
    fn run(
        chain: &LiveChain,
        target: ComputeTarget,
        signal: &[f32],
        channels: usize,
        total: usize,
        block: usize,
    ) -> (u64, Vec<Vec<f32>>) {
        let mut runner = LiveRunner::new(
            chain.clone(),
            target,
            1000.0,
            dspk_ops::base::SampleFormat::F32,
            vec![1.0; channels],
            vec![0.0; channels],
        )
        .unwrap();
        let mut rows = vec![Vec::new(); channels];
        let mut first = None;
        let mut s0 = 0;
        while s0 < total {
            let n = block.min(total - s0);
            let chunk: Vec<u8> = (0..channels)
                .flat_map(|c| signal[c * total + s0..c * total + s0 + n].iter().flat_map(|v| v.to_le_bytes()))
                .collect();
            for out in runner.process(&chunk, n, s0 as u64).unwrap() {
                if let TapOutput::Samples { first_sample, samples, values, .. } = out {
                    first.get_or_insert(first_sample);
                    for c in 0..channels {
                        rows[c].extend_from_slice(&values[c * samples..(c + 1) * samples]);
                    }
                }
            }
            s0 += n;
        }
        (first.unwrap_or(0), rows)
    }

    /// FIR and median, with history carried and output delayed, give the same values in blocks of
    /// any size as in one block, on every runtime.
    #[test]
    fn history_and_delay_ops_are_exact_in_blocks() {
        let text = spec(
            r#""in": {"op": "read"}, "fir": {"op": "fir", "taps": [0.25, 0.5, 0.25]}, "med": {"op": "median", "width": 5, "tap": "out"}"#,
            r#"["in", "fir"], ["fir", "med"]"#,
        );
        let chain = check_live(&text, 2).unwrap();
        assert_eq!(chain.delay_samples, 2, "the median looks 2 ahead; the causal FIR none");
        let (channels, total) = (2usize, 400usize);
        let signal: Vec<f32> = (0..channels * total).map(|i| ((i as f32 * 0.37).sin() * 50.0).round()).collect();
        for target in ComputeTarget::for_tests() {
            let (first_whole, whole) = run(&chain, target, &signal, channels, total, total);
            let (first_blocks, blocks) = run(&chain, target, &signal, channels, total, 7);
            assert_eq!((first_whole, first_blocks), (0, 0));
            assert_eq!(whole, blocks, "{target:?}");
            assert_eq!(whole[0].len(), total - 2, "the last 2 samples wait for the next block");
        }
    }

    /// A delayed op's frames are labelled with the samples they belong to: a centred identity FIR
    /// gives back the input, sample for sample.
    #[test]
    fn delayed_frames_line_up_with_the_input() {
        let text = spec(
            r#""in": {"op": "read"}, "id": {"op": "fir", "taps": [0, 1, 0], "centered": true, "tap": "x"}"#,
            r#"["in", "id"]"#,
        );
        let chain = check_live(&text, 1).unwrap();
        let signal: Vec<f32> = (0..50).map(|i| i as f32).collect();
        for target in ComputeTarget::for_tests() {
            let (first, rows) = run(&chain, target, &signal, 1, 50, 6);
            assert_eq!(first, 0);
            assert_eq!(rows[0], signal[..49].to_vec(), "{target:?}");
        }
    }

    /// The chain run block by block gives what it gives on the whole signal at once (forward filters
    /// carry their state), on every runtime compiled in.
    #[test]
    fn blocks_equal_the_whole() {
        let text = spec(
            r#""in": {"op": "read"}, "hp": {"op": "iir", "band": "highpass", "cutoff": [20], "mode": "forward", "tap": "hp"}, "sq": {"op": "square", "tap": "power"}"#,
            r#"["in", "hp"], ["hp", "sq"]"#,
        );
        let (channels, total, rate) = (3usize, 600usize, 1000.0);
        let signal: Vec<f32> = (0..channels)
            .flat_map(|c| (0..total).map(move |s| ((s as f32 * 0.05 + c as f32).sin() * 100.0).round()))
            .collect();
        // int16 stored, gain 0.5
        let stored: Vec<u8> = signal.iter().flat_map(|&v| ((v / 0.5) as i16).to_le_bytes()).collect();
        let row = |data: &[u8], c: usize, a: usize, b: usize| data[(c * total + a) * 2..(c * total + b) * 2].to_vec();
        for target in ComputeTarget::for_tests() {
            let chain = check_live(&text, channels).unwrap();
            let run = |block: usize| {
                let mut runner = LiveRunner::new(
                    chain.clone(),
                    target,
                    rate,
                    dspk_ops::base::SampleFormat::I16,
                    vec![0.5; channels],
                    vec![0.0; channels],
                )
                .unwrap();
                let mut power = vec![0.0f32; channels * total];
                let mut s0 = 0;
                while s0 < total {
                    let n = block.min(total - s0);
                    let chunk: Vec<u8> = (0..channels).flat_map(|c| row(&stored, c, s0, s0 + n)).collect();
                    for out in runner.process(&chunk, n, s0 as u64).unwrap() {
                        if let TapOutput::Samples { tap: 1, values, .. } = out {
                            for c in 0..channels {
                                power[c * total + s0..c * total + s0 + n].copy_from_slice(&values[c * n..(c + 1) * n]);
                            }
                        }
                    }
                    s0 += n;
                }
                power
            };
            let whole = run(total);
            let blocks = run(37);
            for (a, b) in whole.iter().zip(&blocks) {
                assert!((a - b).abs() <= 1e-3 * a.abs().max(1.0), "{target:?}: {a} vs {b}");
            }
        }
    }
}
