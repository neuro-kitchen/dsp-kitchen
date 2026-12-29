//! Pipelines on a live source: the same spec as for files, run block after block as data arrives.
//!
//! **The rule:** a live input accepts only ops whose output for a block is exact from that block
//! and the state carried from earlier ones. The check ([`check_live`]) names each refused node and
//! why; the device, the app and the CLI call the same function, so they refuse the same things.
//!
//! | [`Timing`] | Ops | Live |
//! |---|---|---|
//! | `Causal` | scale, baseline, clamp, rectify, square, sqrt, log10, CAR, CMR, Laplacian, remap, forward IIR / notch / SOS, crossings | yes |
//! | `History(n)` | causal FIR (n − 1 past samples) | yes: the samples before each block are carried |
//! | `Delay(n)` | centred FIR, median, Teager–Kaiser, Gaussian smoothing | yes: carried history, output `n` samples late (reported) |
//! | `Offline` | zero-phase filters, whitening (fitted on the recording) | never while recording |
//!
//! Resampling a live source is refused for now (its output rate differs from the input's).
//!
//! **The spec on a device** is a pipeline spec with two additions, taken out before the rest is
//! parsed as usual (so files and devices share one format):
//! - a top-level `"live": {"source": "<device source>", "block_ms": 10}`;
//! - on any node, `"tap": "<name>"` (or `{"name": …, "record": true}`): that node's output is
//!   published under the name, and recorded when `record` is set. A `write` node after a node
//!   records it too.
//!
//! The `read` node may name the device's source in `source` instead of `live.source`. Version 1
//! runs one chain without branches.

//! [`check_live`] and the spec's other functions are in `spec`, the block runner in `runner`.

mod runner;
mod spec;
mod timing;

pub use crate::chain::{CrossingParams, Refusal, Timing, op_name, timing};
pub use runner::{LiveRunner, TapOutput};
pub use spec::{
    Actuate, DEFAULT_BLOCK_MS, LiveChain, LiveSettings, LiveStep, LiveTap, LiveTapKind, chain_of_ops, check_live,
    parse_live_spec, spec_of_ops, with_parameter,
};
pub use timing::StepTimes;
