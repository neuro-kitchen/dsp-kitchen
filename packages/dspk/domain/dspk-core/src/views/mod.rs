//! What a screen shows of a recording, stored or through a chain of steps (kitchen's `source.view`):
//! one set of signals for everybody who looks, each with its overview and its tiles.
//!
//! - **The program itself** takes the signal ([`Views::signal`]) and draws from it as from a file
//!   it opened: no message, no copy, no other thread. The buffers a view is read from are those
//!   every other caller is answered from.
//! - **Whoever calls the API** (a server's client, an agent) is answered with the values
//!   ([`Views::answer`]): made once, then moved, never copied on the way out.
//! - **Overviews** are built in the background, nearest what is looked at first, and whoever watches
//!   one is told as it grows ([`Views::watch`]).

mod overviews;
mod signals;
#[cfg(test)]
mod tests;
mod turns;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use dspk::view::{Envelope, SignalBackend, View};
use dspk_ops::base::device::lost::{gpu_lost, note_device_error};
use dspk_ops::base::{ComputeTarget, RecordingInfo, device, lease};
use kitchen_client::{
    Cancel, Method, Overview, Processing, Reply, RuntimeError, SourceView, TellOverview, Viewed, ViewedBlock,
};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::failed;
use crate::plug::Asked;
use crate::recordings::Recordings;
pub(crate) use signals::Signals;

/// The call that says exactly what a signal is.
const INFO: &str = "recording.info";

/// The views of a core's recordings.
#[derive(Clone)]
pub struct Views {
    recordings: Arc<Recordings>,
}

impl Views {
    pub(crate) fn of(recordings: Arc<Recordings>) -> Self {
        Self { recordings }
    }

    /// The signal `source` (`""`: the default) of the recording at `path`, as stored or through
    /// `processing`, for a program that draws in this process. The same request gives the same
    /// object, and clients are answered from it too. The first request of a chain may take seconds
    /// (a whitening is fitted): never on a thread that draws.
    ///
    /// # Errors
    ///
    /// Those of opening the recording, and `invalid` for steps that cannot be applied.
    pub fn signal(&self, path: &Path, source: &str, processing: Option<&Processing>) -> Reply<Arc<dyn SignalBackend>> {
        let signals = self.recordings.signals(path, source)?;
        match steps(processing) {
            Some(processing) => Ok(signals.processed(processing, false)?.signal.clone()),
            None => Ok(signals.stored()?.clone()),
        }
    }

    /// What `view` shows of the recording at `path`.
    ///
    /// # Errors
    ///
    /// `invalid` for a view outside the recording, `io` for one that was cancelled.
    pub fn answer(&self, path: &Path, view: &SourceView, cancel: &Cancel) -> Reply<Viewed> {
        let signals = self.recordings.signals(path, &view.source)?;
        let blocks = blocks_of(view, signals.info())?;
        still_wanted(cancel)?;
        let blocks = match steps(view.processing.as_ref()) {
            Some(processing) => answer_processed(&signals, processing, view, &blocks, cancel)?,
            None => {
                signals.look_at(view.focus, &blocks[0])?;
                let shown = blocks.iter().map(|block| Ok(shown(block, signals.read_stored(block, cancel)?)));
                shown.collect::<Reply<_>>()?
            }
        };
        let mut blocks = blocks.into_iter();
        let ViewedBlock { reduced, complete, shape, values } = blocks.next().unwrap_or_default();
        Ok(Viewed { reduced, complete, shape, values, blocks: blocks.collect() })
    }

    /// Tells `tell` how far an overview is, now and as it is built. A stored signal's is begun, when
    /// nobody looked at it yet; a chain's when a view is.
    ///
    /// # Errors
    ///
    /// As [`Self::signal`].
    pub fn watch(&self, path: &Path, overview: &Overview, tell: TellOverview) -> Reply<()> {
        let signals = self.recordings.signals(path, &overview.source)?;
        match steps(overview.processing.as_ref()) {
            Some(processing) => {
                let gpu = lease::interactive();
                let made = if gpu.is_none() || gpu_lost() {
                    device::with_target(ComputeTarget::Cpu, || signals.processed(processing, true))
                } else {
                    signals.processed(processing, false)
                };
                made?.watch(tell);
            }
            None => signals.watch_stored(tell)?,
        }
        Ok(())
    }
}

/// `processing`, when there is something to apply.
fn steps(processing: Option<&Processing>) -> Option<&Processing> {
    processing.filter(|p| !p.nodes.is_empty())
}

fn cancelled() -> RuntimeError {
    RuntimeError::Io("the view was cancelled".into())
}

fn still_wanted(cancel: &Cancel) -> Reply<()> {
    if cancel.is_cancelled() { Err(cancelled()) } else { Ok(()) }
}

/// The blocks `view` asks for, the first one first, when the signal has them.
fn blocks_of(view: &SourceView, info: &RecordingInfo) -> Reply<Vec<View>> {
    let first = (&view.rows, view.start, view.end, view.width);
    let others = view.blocks.iter().map(|b| (&b.rows, b.start, b.end, b.width));
    let block = |(rows, start, end, width): (&Vec<u32>, u64, u64, u32)| {
        let channels: Vec<usize> = rows.iter().map(|&row| row as usize).collect();
        let block = View { channels, start, end, width: width as usize };
        block.validate(info.channel_count(), info.samples).map_err(failed)?;
        let mut seen = vec![false; info.channel_count()];
        match block.channels.iter().find(|&&c| std::mem::replace(&mut seen[c], true)) {
            Some(twice) => Err(RuntimeError::Invalid(format!("channel {twice} is asked for twice"))),
            None => Ok(block),
        }
    };
    std::iter::once(first).chain(others).map(block).collect()
}

/// `block` as it was read: its values are moved.
fn shown(block: &View, envelope: Envelope) -> ViewedBlock {
    let rows = block.channels.len() as u64;
    match envelope {
        Envelope::Samples(values) => {
            ViewedBlock { reduced: false, complete: true, shape: vec![rows, block.samples()], values }
        }
        Envelope::Columns { values, complete } => {
            let shape = vec![rows, block.width as u64, 2];
            ViewedBlock { reduced: true, complete, shape, values: values.into_flattened() }
        }
    }
}

/// `blocks` through `processing`: on the GPU, or on the CPU while a sort holds it or when it was
/// lost, with the same chain.
fn answer_processed(
    signals: &Signals,
    processing: &Processing,
    view: &SourceView,
    blocks: &[View],
    cancel: &Cancel,
) -> Reply<Vec<ViewedBlock>> {
    let answer = |on_cpu: bool| -> Reply<Vec<ViewedBlock>> {
        let made = signals.processed(processing, on_cpu)?;
        let _turn = made.turns.take(view.order, cancel).ok_or_else(cancelled)?;
        match view.focus {
            // What is built ahead uses the device: not while it is another's
            Some(sample) if !on_cpu => made.signal.focus(sample),
            focus => signals.look_at(focus, &blocks[0])?,
        }
        if view.speed != 0.0 && !on_cpu {
            made.signal.playing(view.speed);
        }
        let one = |block: &View| {
            let mut out = Envelope::Samples(Vec::new());
            made.signal.view_cancellable(block, &mut out, cancel.flag()).map_err(failed)?;
            // A view that was stopped holds nothing to show
            still_wanted(cancel)?;
            Ok(shown(block, out))
        };
        blocks.iter().map(one).collect()
    };
    let gpu = lease::interactive();
    let cpu = || device::with_target(ComputeTarget::Cpu, || answer(true));
    if gpu.is_none() || gpu_lost() {
        return cpu();
    }
    match answer(false) {
        Err(e) if note_device_error(&e.to_string()) => cpu(),
        other => other,
    }
}

/// The body of `recording.info`.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct InfoBody {
    path: PathBuf,
    #[serde(default)]
    source: String,
}

/// The calls answered here.
pub(crate) fn methods() -> Vec<Method> {
    vec![Method {
        name: INFO.into(),
        summary: "What a signal of a recording is, exactly: its channels with their gains and units, its samples, \
                  its rate and start as fractions. For a program that draws it."
            .into(),
        changes: false,
        starts_run: false,
        takes: json!({
            "type": "object",
            "required": ["path"],
            "additionalProperties": false,
            "properties": {
                "path": { "type": "string", "description": "The recording, as `sources` names it" },
                "source": { "type": "string", "description": "Which of its signals; left out: its default" },
            },
        }),
        gives: json!({
            "type": "object",
            "properties": {
                "source": { "type": "string", "description": "The signal's id" },
                "info": { "type": "object" },
            },
        }),
    }]
}

/// Answers one of [`methods`].
pub(crate) fn call(asked: &Asked, method: &str, body: Value) -> Reply<Value> {
    if method != INFO {
        return Err(RuntimeError::NotFound(format!("no call {method} (see `methods`)")));
    }
    let body: InfoBody = serde_json::from_value(body).map_err(|e| RuntimeError::Invalid(format!("{method}: {e}")))?;
    let signals = asked.recordings.signals(&asked.path(&body.path)?, &body.source)?;
    let info = serde_json::to_value(signals.info()).map_err(|e| RuntimeError::Io(e.to_string()))?;
    Ok(json!({ "source": signals.source(), "info": info }))
}
