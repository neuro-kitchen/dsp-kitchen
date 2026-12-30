//! Newer versions of the steps of a session: which there are (`session.updates`), and what one would
//! change on the user's own recording (`session.compare_version`). Taking one is an edit of the
//! session (`take_version`): neither call here changes anything.
//!
//! A comparison is a run, so it can be cancelled and is recorded: it reads a short part of the
//! recording through the chain of the view twice, once with each version, and keeps the numbers and
//! both envelopes, never the signals.

use std::ops::Range;
use std::path::PathBuf;
use std::sync::Arc;

use dspk_ops::base::compute::release_device_memory;
use dspk_ops::base::device::lost::gpu_lost;
use dspk_ops::base::{ComputeTarget, RecordingInfo, device, lease};
use dspk_pipeline::Node;
use dspk_session::session::ViewDoc;
use dspk_session::versions::{Update, updates};
use kitchen_client::{AppRun, Cancel, Made, Method, Processing, Reply, RuntimeError};
use kitchen_contract::ParamValue;
use schemars::JsonSchema;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::plug::Asked;
use crate::{failed, schema_of};

pub(crate) const UPDATES: &str = "session.updates";
pub(crate) const COMPARE: &str = "session.compare_version";

/// Compared when no end is given: enough to see a filter's change, a moment to compute.
const DEFAULT_SEC: f64 = 2.0;
/// Channels compared when none are named.
const DEFAULT_CHANNELS: usize = 8;
/// Columns of an envelope when no width is given, and the most there are.
const DEFAULT_WIDTH: usize = 400;
const MAX_WIDTH: usize = 2000;
/// Channels of one comparison: its record holds their envelopes.
const MAX_CHANNELS: usize = 32;
/// Samples read at a time: a cancel is heard between.
const PIECE: u64 = 1 << 15;

/// The body of `session.updates`.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct UpdatesBody {
    /// The session's document id.
    doc: String,
}

/// What `session.updates` gives.
#[derive(Debug, Serialize, JsonSchema)]
struct Updates {
    /// The steps with a newer version of their operation; none: every step has the newest.
    updates: Vec<Update>,
}

/// The body of `session.compare_version`.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct CompareBody {
    /// The session's document id.
    doc: String,
    /// The step, as `session.updates` names it.
    step: String,
    /// The version to compare with the one it has; left out: the newest.
    #[serde(default)]
    version: Option<u32>,
    /// A view whose chain it is in; left out: the first one.
    #[serde(default)]
    view: Option<String>,
    /// The part compared, in seconds from the recording's start; left out: where the view is, for
    /// 2 s at most.
    #[serde(default)]
    start_sec: Option<f64>,
    #[serde(default)]
    end_sec: Option<f64>,
    /// The channels compared, 32 at most; left out: the first 8 of the view.
    #[serde(default)]
    channels: Option<Vec<usize>>,
    /// Columns of the envelopes, 2000 at most (default 400).
    #[serde(default)]
    width: Option<usize>,
    /// What computes: `cpu`, or left out for the device in use here.
    #[serde(default)]
    device: Option<String>,
}

/// What the record of `session.compare_version` says.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Comparison {
    pub step: String,
    pub view: String,
    /// Its operation.
    pub op: String,
    /// The version the step has, and the one it is compared with.
    pub pinned: u32,
    pub other: u32,
    /// What changed between them and why.
    pub changed: String,
    pub start_sec: f64,
    pub end_sec: f64,
    pub sample_rate_hz: f64,
    /// The signal's unit; empty: none is known.
    pub unit: String,
    #[serde(flatten)]
    pub difference: Difference,
    /// Both signals and their difference, for drawing.
    pub channels: Vec<ComparedChannel>,
}

/// How far the other version's signal is from the pinned one's, over every channel compared.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Difference {
    /// The largest, as a size.
    pub largest: f64,
    /// The channel and second of the recording where the largest is; null: there is no difference.
    pub largest_at: Option<Place>,
    /// Root mean square.
    pub rms: f64,
    /// Of the signal as the pinned version computes it.
    pub signal_rms: f64,
    /// `rms` over `signal_rms`; null for a signal that is zero.
    pub relative: Option<f64>,
    /// Samples where one of the two is not a finite number: they are in no other number here.
    pub not_finite: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Place {
    pub channel: usize,
    pub sec: f64,
}

/// One channel of a comparison: `[min, max]` per column, null where nothing is finite.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ComparedChannel {
    pub channel: usize,
    pub pinned: Vec<Option<[f32; 2]>>,
    pub other: Vec<Option<[f32; 2]>>,
    /// The other minus the pinned.
    pub difference: Vec<Option<[f32; 2]>>,
}

pub(crate) fn methods() -> Vec<Method> {
    vec![
        Method {
            name: UPDATES.into(),
            summary: "The steps of a session whose operation has a newer version than the one they were made with, \
                      and what changed. A step keeps its version, and its numbers, until the edit `take_version`: \
                      an older one is a right choice."
                .into(),
            changes: false,
            starts_run: false,
            takes: schema_of::<UpdatesBody>(),
            gives: schema_of::<Updates>(),
        },
        Method {
            name: COMPARE.into(),
            summary: "Computes a short part of the user's recording with the version a step has and with another \
                      (the newest), and says how far apart they are: the largest difference and where, the rms, and \
                      relative to the signal. Changes nothing; to take the version: the edit `take_version`."
                .into(),
            changes: false,
            starts_run: true,
            takes: schema_of::<CompareBody>(),
            gives: schema_of::<Comparison>(),
        },
    ]
}

fn body_of<T: DeserializeOwned>(method: &str, body: Value) -> Reply<T> {
    serde_json::from_value(body).map_err(|e| RuntimeError::Invalid(format!("{method}: {e}")))
}

/// Answers `session.updates`.
pub(crate) fn call(asked: &Asked, body: Value) -> Reply<Value> {
    let body: UpdatesBody = body_of(UPDATES, body)?;
    let doc = asked.session(&body.doc)?;
    serde_json::to_value(Updates { updates: updates(&doc) }).map_err(|e| RuntimeError::Io(e.to_string()))
}

/// A comparison that was asked for, with all it needs.
struct Compare {
    recordings: Arc<crate::Recordings>,
    recording: PathBuf,
    source: String,
    pinned: Processing,
    other: Processing,
    samples: Range<u64>,
    channels: Vec<usize>,
    width: usize,
    /// What its record says before anything is computed.
    said: Comparison,
}

/// The run of `session.compare_version`.
pub(crate) fn start(asked: &Asked, body: Value) -> Reply<AppRun> {
    let body: CompareBody = body_of(COMPARE, body)?;
    let on_cpu = match body.device.as_deref() {
        None => false,
        Some("cpu") => true,
        Some(other) => {
            return Err(RuntimeError::Invalid(format!("no device {other:?}: `cpu`, or left out for the one in use")));
        }
    };
    let compare = compare_of(asked, &body)?;
    let (step, version) = (ParamValue::Text(body.step), ParamValue::Integer(i64::from(compare.said.other)));
    let run = AppRun::new(move |cancel, progress| {
        // As a view is answered: on the CPU while a sort holds the GPU, or when it was lost
        let gpu = lease::interactive();
        let done = if on_cpu || gpu.is_none() || gpu_lost() {
            device::with_target(ComputeTarget::Cpu, || compare.run(true, cancel, progress))
        } else {
            compare.run(false, cancel, progress)
        };
        drop(gpu);
        release_device_memory();
        let Value::Object(said) = serde_json::to_value(done?).map_err(|e| e.to_string())? else {
            return Err("a comparison is an object".into());
        };
        Ok(said.into_iter().fold(Made::nothing(), |made, (name, value)| made.with(name, value)))
    });
    Ok(run.with("step", step).with("version", version))
}

fn compare_of(asked: &Asked, body: &CompareBody) -> Reply<Compare> {
    let invalid = |why: String| RuntimeError::Invalid(why);
    let doc = asked.session(&body.doc)?;
    let has = |view: &&ViewDoc| view.op(&body.step).is_some();
    let view = match &body.view {
        Some(id) => doc.view(id).ok_or_else(|| RuntimeError::NotFound(format!("no view {id:?}")))?,
        None => doc.views.iter().find(has).ok_or_else(|| {
            RuntimeError::NotFound(format!("no view has the step {:?}: see `ops` of the session's views", body.step))
        })?,
    };
    let at = view.ops.iter().position(|op| op.id == body.step);
    let at = at.ok_or_else(|| RuntimeError::NotFound(format!("{} has no step {:?}", view.id, body.step)))?;
    let node = &view.ops[at].node;
    if matches!(node, Node::Crossings { .. } | Node::Resample { .. }) {
        let op = node.op_name();
        return Err(invalid(format!("{op} is not shown on a view: write the view with each version to compare them")));
    }
    let mut other = node.clone();
    other.take_version(body.version.unwrap_or_else(|| node.newest())).map_err(invalid)?;
    if other.version() == node.version() {
        return Err(invalid(format!("{} has version {} of {}", body.step, node.version(), node.op_name())));
    }
    let versions = node.versions().iter();
    let (from, to) = (node.version().min(other.version()), node.version().max(other.version()));
    let changed: Vec<&str> = versions.filter(|v| v.version > from && v.version <= to).map(|v| v.changed).collect();

    let recording = asked.path(&view.recording.path)?;
    let source = view.recording.source.clone().unwrap_or_default();
    let signals = asked.recordings.signals(&recording, &source)?;
    let info = signals.info();
    let samples = part(info, view.display.window, body.start_sec, body.end_sec)?;
    let all = view.recording.channels.clone().unwrap_or_else(|| (0..info.channel_count()).collect());
    let channels = match &body.channels {
        Some(named) if named.is_empty() || named.len() > MAX_CHANNELS => {
            return Err(invalid(format!("compare 1 to {MAX_CHANNELS} channels, not {}", named.len())));
        }
        Some(named) => match named.iter().find(|c| !all.contains(c)) {
            Some(c) => return Err(invalid(format!("{} has no channel {c}", view.id))),
            None => named.clone(),
        },
        None => all.iter().copied().take(DEFAULT_CHANNELS).collect(),
    };
    // The chain as the view shows it, the step on whether it is or not
    let chain = |node: &Node| -> Reply<Processing> {
        let ops = view.ops.iter().enumerate().filter(|(i, op)| op.enabled || *i == at);
        let nodes = ops.map(|(i, op)| serde_json::to_value(if i == at { node } else { &op.node }));
        let nodes = nodes.collect::<Result<_, _>>().map_err(|e| RuntimeError::Io(e.to_string()))?;
        Ok(Processing { rows: all.iter().map(|&c| c as u32).collect(), nodes })
    };
    let rate = info.sample_rate_hz();
    let said = Comparison {
        step: body.step.clone(),
        view: view.id.clone(),
        op: node.op_name().into(),
        pinned: node.version(),
        other: other.version(),
        changed: changed.join(" "),
        start_sec: samples.start as f64 / rate,
        end_sec: samples.end as f64 / rate,
        sample_rate_hz: rate,
        unit: info.channels.get(channels[0]).map(|c| c.unit.symbol().to_string()).unwrap_or_default(),
        difference: Difference::default(),
        channels: Vec::new(),
    };
    let length = (samples.end - samples.start) as usize;
    Ok(Compare {
        recordings: asked.recordings.clone(),
        recording,
        source,
        pinned: chain(node)?,
        other: chain(&other)?,
        width: body.width.unwrap_or(DEFAULT_WIDTH).clamp(1, MAX_WIDTH).min(length),
        samples,
        channels,
        said,
    })
}

/// The samples from `start` to `end` (s); without them, the first of `window` (what the view shows)
/// or of the recording.
fn part(info: &RecordingInfo, window: Option<[f64; 2]>, start: Option<f64>, end: Option<f64>) -> Reply<Range<u64>> {
    let rate = info.sample_rate_hz();
    let total = info.samples as f64 / rate;
    let shown = window.filter(|[a, b]| start.is_none() && *a >= 0.0 && b > a && *a < total);
    let start = start.or(shown.map(|[a, _]| a)).unwrap_or(0.0);
    let end = end.unwrap_or_else(|| shown.map_or(f64::INFINITY, |[_, b]| b).min(start + DEFAULT_SEC));
    if !(start >= 0.0 && end > start && start < total) {
        return Err(RuntimeError::Invalid(format!("no part from {start} s to {end} s: the recording has {total} s")));
    }
    let first = ((start * rate).round() as u64).min(info.samples.saturating_sub(1));
    let last = ((end.min(total) * rate).round() as u64).clamp(first + 1, info.samples);
    Ok(first..last)
}

impl Compare {
    /// `on_cpu`: this thread computes there.
    fn run(&self, on_cpu: bool, cancel: &Cancel, progress: &mut dyn FnMut(usize, usize)) -> Result<Comparison, String> {
        let signals = self.recordings.signals(&self.recording, &self.source).map_err(|e| e.to_string())?;
        let read = |processing: &Processing| signals.processed(processing, on_cpu).map_err(|e| e.to_string());
        let (pinned, other) = (read(&self.pinned)?, read(&self.other)?);
        let mut found = Found::new(self.channels.len(), self.samples.clone(), self.width);
        let pieces = (self.samples.end - self.samples.start).div_ceil(PIECE) as usize;
        let (mut a, mut b) = (Vec::new(), Vec::new());
        for i in 0..pieces {
            if cancel.is_cancelled() {
                return Err("the comparison was cancelled".into());
            }
            progress(i, pieces);
            let start = self.samples.start + i as u64 * PIECE;
            let piece = start..(start + PIECE).min(self.samples.end);
            let values = self.channels.len() * (piece.end - piece.start) as usize;
            for (signal, out) in [(&pinned.signal, &mut a), (&other.signal, &mut b)] {
                out.resize(values, 0.0);
                signal.read_processed(&self.channels, piece.clone(), out).map_err(|e| failed(e).to_string())?;
            }
            found.add(piece, &a, &b);
        }
        progress(pieces, pieces);
        let mut said = self.said.clone();
        (said.difference, said.channels) = found.end(&self.channels, said.sample_rate_hz);
        Ok(said)
    }
}

/// `[min, max]` per column, one row per channel.
struct Columns(Vec<Option<[f32; 2]>>);

impl Columns {
    fn add(&mut self, at: usize, value: f32) {
        if value.is_finite() {
            let column = self.0[at].get_or_insert([value, value]);
            *column = [column[0].min(value), column[1].max(value)];
        }
    }
}

/// The difference as it is found, piece by piece.
struct Found {
    samples: Range<u64>,
    width: usize,
    /// The largest, its channel's place among those compared, its sample.
    largest: (f64, usize, u64),
    squares: f64,
    signal: f64,
    count: u64,
    not_finite: u64,
    pinned: Columns,
    other: Columns,
    difference: Columns,
}

impl Found {
    fn new(channels: usize, samples: Range<u64>, width: usize) -> Self {
        let columns = || Columns(vec![None; channels * width]);
        Self {
            samples,
            width,
            largest: (0.0, 0, 0),
            squares: 0.0,
            signal: 0.0,
            count: 0,
            not_finite: 0,
            pinned: columns(),
            other: columns(),
            difference: columns(),
        }
    }

    /// Adds the samples `piece` of every channel (channel by channel in `a` and `b`).
    fn add(&mut self, piece: Range<u64>, a: &[f32], b: &[f32]) {
        let (n, total) = ((piece.end - piece.start) as usize, self.samples.end - self.samples.start);
        for (row, (a, b)) in a.chunks_exact(n).zip(b.chunks_exact(n)).enumerate() {
            for (i, (&a, &b)) in a.iter().zip(b).enumerate() {
                let sample = piece.start + i as u64;
                let column = ((sample - self.samples.start) as u128 * self.width as u128 / total as u128) as usize;
                let at = row * self.width + column;
                self.pinned.add(at, a);
                self.other.add(at, b);
                if !(a.is_finite() && b.is_finite()) {
                    self.not_finite += 1;
                    continue;
                }
                let apart = f64::from(b) - f64::from(a);
                self.difference.add(at, apart as f32);
                if apart.abs() > self.largest.0 {
                    self.largest = (apart.abs(), row, sample);
                }
                self.squares += apart * apart;
                self.signal += f64::from(a) * f64::from(a);
                self.count += 1;
            }
        }
    }

    fn end(self, channels: &[usize], rate: f64) -> (Difference, Vec<ComparedChannel>) {
        let count = self.count.max(1) as f64;
        let (rms, signal_rms) = ((self.squares / count).sqrt(), (self.signal / count).sqrt());
        let (largest, row, sample) = self.largest;
        let difference = Difference {
            largest,
            largest_at: (largest > 0.0).then(|| Place { channel: channels[row], sec: sample as f64 / rate }),
            rms,
            signal_rms,
            relative: (signal_rms > 0.0).then(|| rms / signal_rms),
            not_finite: self.not_finite,
        };
        let row = |of: &Columns, i: usize| of.0[i * self.width..(i + 1) * self.width].to_vec();
        let compared = channels.iter().enumerate().map(|(i, &channel)| ComparedChannel {
            channel,
            pinned: row(&self.pinned, i),
            other: row(&self.other, i),
            difference: row(&self.difference, i),
        });
        (difference, compared.collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_difference_is_the_same_in_one_piece_or_several() {
        // Two channels of 6 samples, from sample 10
        let a: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 0.0, 0.0, f32::NAN, 0.0, 0.0, 0.0];
        let mut b = a.clone();
        (b[1], b[10]) = (2.5, -2.0);
        let whole = {
            let mut found = Found::new(2, 10..16, 3);
            found.add(10..16, &a, &b);
            found.end(&[4, 7], 10.0)
        };
        let pieces = {
            let mut found = Found::new(2, 10..16, 3);
            let cut = |v: &[f32], r: Range<usize>| [&v[r.clone()], &v[r.start + 6..r.end + 6]].concat();
            found.add(10..14, &cut(&a, 0..4), &cut(&b, 0..4));
            found.add(14..16, &cut(&a, 4..6), &cut(&b, 4..6));
            found.end(&[4, 7], 10.0)
        };
        assert_eq!(whole, pieces);
        let (difference, channels) = whole;
        assert_eq!((difference.largest, difference.not_finite), (2.0, 1));
        assert_eq!(difference.largest_at, Some(Place { channel: 7, sec: 1.4 }));
        assert!((difference.rms - (4.25f64 / 11.0).sqrt()).abs() < 1e-12, "{difference:?}");
        assert!((difference.signal_rms - (91.0f64 / 11.0).sqrt()).abs() < 1e-12);
        assert_eq!(channels[0].pinned, [Some([1.0, 2.0]), Some([3.0, 4.0]), Some([5.0, 6.0])]);
        assert_eq!(channels[0].difference, [Some([0.0, 0.5]), Some([0.0, 0.0]), Some([0.0, 0.0])]);
        assert_eq!(channels[1].pinned[1], Some([0.0, 0.0]), "the finite one of two");
        assert_eq!(channels[1].difference[2], Some([-2.0, 0.0]));
    }

    #[test]
    fn nothing_differs_when_nothing_does() {
        let mut found = Found::new(1, 0..4, 2);
        found.add(0..4, &[0.0; 4], &[0.0; 4]);
        let (difference, _) = found.end(&[0], 10.0);
        assert_eq!(difference, Difference::default());
    }
}
