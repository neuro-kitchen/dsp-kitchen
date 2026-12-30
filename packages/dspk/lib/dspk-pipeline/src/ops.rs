//! The operations as people and agents are shown them: their families, titles and starting values,
//! presets, what each parameter may be ([`limits`]), and how one reads in a line. It draws nothing:
//! the app adds its icons and its own items (sources, views), `dspk-session` makes kitchen's
//! catalog of it (`dspk_session::catalog`).

use serde_json::{Value, json};

use crate::{Band, Mode, Node};

/// An op of a [`Family`].
#[derive(Debug, Clone, PartialEq)]
pub struct Op {
    /// Its title.
    pub title: &'static str,
    /// What it does, in a line.
    pub hint: &'static str,
    /// The node a new one starts from, as the spec's JSON.
    pub node: Value,
}

/// Ops of one kind, in the order they are listed.
#[derive(Debug, Clone, PartialEq)]
pub struct Family {
    /// Also a menu's title.
    pub name: &'static str,
    pub items: Vec<Op>,
}

fn op(title: &'static str, hint: &'static str, node: Value) -> Op {
    Op { title, hint, node }
}

/// Every op, by family, in tree and menu order. Each is one op type of the spec; its values are set
/// after, from [`presets`] or one by one. Scripts are not here: each file is an op of its own.
pub fn families() -> Vec<Family> {
    #[allow(unused_mut)]
    let mut families = vec![
        Family {
            name: "Channels",
            items: vec![op(
                "Remap",
                "Reorder, drop and name channels (a channel table, or a map file)",
                json!({"op": "remap", "pairs": []}),
            )],
        },
        Family {
            name: "Filter",
            items: vec![
                op(
                    "IIR",
                    "Butterworth, Chebyshev or Bessel; band-, high-, low-pass or band-stop",
                    json!({"op": "iir", "band": "bandpass", "cutoff": [300.0, 6000.0]}),
                ),
                op(
                    "FIR",
                    "Taps you give (a moving average to start)",
                    json!({"op": "fir", "taps": [0.2, 0.2, 0.2, 0.2, 0.2], "centered": true}),
                ),
                op(
                    "SOS",
                    "Second-order sections you give",
                    json!({"op": "sos", "sections": [[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]]}),
                ),
                op("Notch", "One frequency out (mains hum)", json!({"op": "notch", "freq": 60.0, "q": 30.0})),
            ],
        },
        Family {
            name: "Reference",
            items: vec![
                op("CMR", "Common median reference", json!({"op": "cmr"})),
                op("CAR", "Common average reference", json!({"op": "car"})),
                op(
                    "Laplacian",
                    "Each electrode minus its grid neighbours (HD-EMG, ECoG)",
                    json!({"op": "laplacian", "grid": [4, 8]}),
                ),
                op(
                    "Whiten",
                    "Decorrelates the channels (ZCA), fitted on the signal before it",
                    json!({"op": "whiten"}),
                ),
            ],
        },
        Family {
            name: "Smooth",
            items: vec![
                op("Median", "Running median in time", json!({"op": "median", "width": 5})),
                op("Gaussian", "Gaussian smoothing in time", json!({"op": "gaussian_smooth", "sigma_samples": 2.0})),
            ],
        },
        Family {
            name: "Transform",
            items: vec![
                op("Scale", "a · x + b", json!({"op": "scale", "alpha": 1.0, "beta": 0.0})),
                op("Subtract baseline", "x − baseline", json!({"op": "subtract_baseline", "baseline": 0.0})),
                op("Clamp", "Limits the values", json!({"op": "clamp", "min": -1000.0, "max": 1000.0})),
                op("Teager–Kaiser", "Instantaneous energy (spike detection)", json!({"op": "teager_kaiser"})),
                op("Rectify", "|x| (then a low-pass: an envelope)", json!({"op": "rectify"})),
                op("Square", "x² (instantaneous power)", json!({"op": "square"})),
                op("Square root", "√x (after a squared, smoothed signal: RMS)", json!({"op": "sqrt"})),
                op("Log₁₀", "log₁₀ |x| (energies over decades)", json!({"op": "log10"})),
            ],
        },
        Family {
            name: "Events",
            items: vec![op(
                "Crossings",
                "Events where each channel goes past a level and back (onsets, offsets, peaks); then Write saves them as an event set",
                json!({"op": "crossings", "level": 50.0, "release": 25.0, "refractory_ms": 50.0}),
            )],
        },
        Family {
            name: "Rate",
            items: vec![op(
                "Resample",
                "up / down (polyphase FIR); the last op before Write",
                json!({"op": "resample", "up": 1, "down": 2}),
            )],
        },
    ];
    #[cfg(any(test, feature = "test-ops"))]
    families.push(Family {
        name: "Test",
        items: vec![op("Test gain", "An op with two versions", json!({"op": "test_gain", "gain": 2.0}))],
    });
    families
}

/// The node a new `op` (its name in the spec: `iir`) starts from, with the op's newest version.
pub fn template(op: &str) -> Option<Node> {
    let mut items = families().into_iter().flat_map(|f| f.items);
    items.find(|item| item.node["op"] == op).and_then(|item| {
        let mut node: Node = serde_json::from_value(item.node).ok()?;
        node.pin_newest();
        Some(node)
    })
}

/// What a parameter may be, beside its type.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Limits {
    /// The least it may be.
    pub min: Option<f64>,
    /// The most it may be.
    pub max: Option<f64>,
    pub unit: Option<&'static str>,
    /// What it is, where its name does not say it.
    pub hint: &'static str,
}

/// The least frequency, width or time that is one: above zero.
const ABOVE_ZERO: f64 = 0.001;

/// What parameter `name` of `op` may be, both as `dspk_session::kitchen` flattens them (`low_hz`
/// and `high_hz` are an IIR's `cutoff`). What depends on the recording (half its sample rate, its
/// number of channels) is checked where the recording is known.
pub fn limits(op: &str, name: &str) -> Limits {
    let unit = [("_hz", "Hz"), ("_db", "dB"), ("_ms", "ms"), ("_s", "s"), ("_samples", "samples")]
        .into_iter()
        .find(|(suffix, _)| name.ends_with(suffix))
        .map(|(_, unit)| unit);
    let least = |min: f64, hint: &'static str| Limits { min: Some(min), unit, hint, ..Limits::default() };
    match (op, name) {
        ("iir", "low_hz") => {
            least(ABOVE_ZERO, "A band's low edge, and a high-pass's cutoff; below half the sample rate")
        }
        ("iir", "high_hz") => {
            least(ABOVE_ZERO, "A band's high edge, and a low-pass's cutoff; below half the sample rate")
        }
        ("iir", "cutoff_hz") => least(ABOVE_ZERO, "Below half the sample rate"),
        ("iir", "order") => least(1.0, ""),
        ("iir", "ripple_db") => least(ABOVE_ZERO, "Pass-band ripple, of a chebyshev1 design"),
        ("notch", "freq") => Limits { unit: Some("Hz"), ..least(ABOVE_ZERO, "Below half the sample rate") },
        ("notch", "q") => least(ABOVE_ZERO, "Higher is narrower"),
        ("median", "width") => Limits { unit: Some("samples"), ..least(1.0, "An odd number of samples") },
        ("gaussian_smooth", "sigma_samples") => least(ABOVE_ZERO, ""),
        ("laplacian", "rows" | "cols") => least(1.0, "The electrode grid: rows by columns is the number of channels"),
        ("whiten", "epsilon") => least(0.0, "Regularises the covariance (in the signal's unit squared)"),
        ("whiten", "fit_s") => least(ABOVE_ZERO, "Seconds of signal it is fitted on"),
        ("whiten", "chunks") => least(1.0, "Chunks those seconds are taken in, spread over the recording"),
        ("crossings", "level") => Limits { hint: "In the signal's unit, after the ops before", ..Limits::default() },
        ("crossings", "release") => {
            Limits { hint: "The level an event ends at, between the baseline and `level`", ..Limits::default() }
        }
        ("crossings", "min_duration_ms") => least(0.0, "Shorter events are dropped"),
        ("crossings", "refractory_ms") => least(0.0, "Onsets this soon after an event's end are ignored"),
        ("resample", "up" | "down") => least(1.0, "The new rate is the rate times `up` over `down`"),
        ("resample", "beta") => least(0.0, "Of the Kaiser window"),
        ("remap", "base") => Limits { max: Some(1.0), ..least(0.0, "Whether channels are counted from 0 or 1") },
        _ => Limits { unit, ..Limits::default() },
    }
}

/// The type name of an op node (`IIR`, `CMR`, …).
pub fn type_name(node: &Node) -> &'static str {
    match node {
        Node::Iir { .. } => "IIR",
        Node::Fir { .. } => "FIR",
        Node::Sos { .. } => "SOS",
        Node::Notch { .. } => "Notch",
        Node::Car {} => "CAR",
        Node::Cmr {} => "CMR",
        Node::Median { .. } => "Median",
        Node::GaussianSmooth { .. } => "Gaussian",
        Node::Scale { .. } => "Scale",
        Node::SubtractBaseline { .. } => "Subtract baseline",
        Node::Clamp { .. } => "Clamp",
        Node::TeagerKaiser { .. } => "Teager–Kaiser",
        Node::Rectify {} => "Rectify",
        Node::Square {} => "Square",
        Node::Sqrt {} => "Square root",
        Node::Log10 {} => "Log₁₀",
        Node::Laplacian { .. } => "Laplacian",
        Node::Whiten { .. } => "Whiten",
        Node::Crossings { .. } => "Crossings",
        Node::Script { .. } => "Script",
        Node::Resample { .. } => "Resample",
        Node::Remap { .. } => "Remap",
        Node::Read { .. } => "Read",
        Node::Write { .. } => "Write",
        #[cfg(any(test, feature = "test-ops"))]
        Node::TestGain { .. } => "Test gain",
    }
}

/// Presets of an op type: label and the node's values (`IIR`: the usual bands).
pub fn presets(node: &Node) -> Vec<(&'static str, Value)> {
    let iir = |band: &str, cutoff: Value, design: &str, order: u32| json!({"op": "iir", "band": band, "cutoff": cutoff, "design": design, "order": order});
    match node {
        Node::Iir { .. } => vec![
            (
                "Spikes · band-pass 300–6000 Hz (Butterworth 3)",
                iir("bandpass", json!([300.0, 6000.0]), "butterworth", 3),
            ),
            ("Spikes · high-pass 300 Hz (Butterworth 3)", iir("highpass", json!([300.0]), "butterworth", 3)),
            ("LFP · low-pass 300 Hz (Butterworth 4)", iir("lowpass", json!([300.0]), "butterworth", 4)),
            ("EMG · band-pass 20–450 Hz (Butterworth 4)", iir("bandpass", json!([20.0, 450.0]), "butterworth", 4)),
            ("ECG · band-pass 0.5–40 Hz (Butterworth 2)", iir("bandpass", json!([0.5, 40.0]), "butterworth", 2)),
            ("EEG · band-pass 1–70 Hz (Butterworth 4)", iir("bandpass", json!([1.0, 70.0]), "butterworth", 4)),
            ("Mains · band-stop 58–62 Hz (Butterworth 2)", iir("bandstop", json!([58.0, 62.0]), "butterworth", 2)),
            ("Mains · band-stop 48–52 Hz (Butterworth 2)", iir("bandstop", json!([48.0, 52.0]), "butterworth", 2)),
        ],
        Node::Notch { .. } => vec![
            ("Mains 60 Hz", json!({"op": "notch", "freq": 60.0, "q": 30.0})),
            ("Mains 50 Hz", json!({"op": "notch", "freq": 50.0, "q": 30.0})),
            ("Harmonic 120 Hz", json!({"op": "notch", "freq": 120.0, "q": 30.0})),
        ],
        Node::Median { .. } => vec![
            ("3 samples", json!({"op": "median", "width": 3})),
            ("5 samples", json!({"op": "median", "width": 5})),
            ("9 samples", json!({"op": "median", "width": 9})),
        ],
        Node::GaussianSmooth { .. } => vec![
            ("σ 1 sample", json!({"op": "gaussian_smooth", "sigma_samples": 1.0})),
            ("σ 2 samples", json!({"op": "gaussian_smooth", "sigma_samples": 2.0})),
            ("σ 5 samples", json!({"op": "gaussian_smooth", "sigma_samples": 5.0})),
        ],
        Node::Fir { .. } => vec![
            ("Derivative (first difference)", json!({"op": "fir", "taps": [1.0, -1.0], "centered": false})),
            ("Moving average, 5 taps", json!({"op": "fir", "taps": [0.2, 0.2, 0.2, 0.2, 0.2], "centered": true})),
            (
                "Moving average, 9 taps",
                json!({"op": "fir", "taps": [0.111111, 0.111111, 0.111111, 0.111111, 0.111111, 0.111111, 0.111111, 0.111111, 0.111111], "centered": true}),
            ),
        ],
        Node::Laplacian { .. } => vec![
            ("Grid 4 × 8 (32 electrodes)", json!({"op": "laplacian", "grid": [4, 8]})),
            ("Grid 8 × 4 (32 electrodes)", json!({"op": "laplacian", "grid": [8, 4]})),
            ("Grid 8 × 8 (64 electrodes)", json!({"op": "laplacian", "grid": [8, 8]})),
            ("Grid 16 × 4 (64 electrodes)", json!({"op": "laplacian", "grid": [16, 4]})),
        ],
        Node::Scale { .. } => vec![
            ("Invert", json!({"op": "scale", "alpha": -1.0, "beta": 0.0})),
            ("µV → mV", json!({"op": "scale", "alpha": 0.001, "beta": 0.0})),
        ],
        _ => Vec::new(),
    }
}

/// `.bandpass(300.0, 6000.0, order = 3)`: the op as a Flow operator call.
pub fn flow_call(node: &Node) -> String {
    let n = |v: f64| if v.fract() == 0.0 { format!("{v:.1}") } else { format!("{v}") };
    match node {
        Node::Iir { band, cutoff, order, mode, .. } => {
            let phase = if *mode == Mode::ForwardBackward { "" } else { ", causal = true" };
            match (band, cutoff.as_slice()) {
                (Band::Bandpass, [lo, hi]) => format!(".bandpass({}, {}, order = {order}{phase})", n(*lo), n(*hi)),
                (Band::Bandstop, [lo, hi]) => format!(".bandstop({}, {}, order = {order}{phase})", n(*lo), n(*hi)),
                (Band::Highpass, [f]) => format!(".highpass({}, order = {order}{phase})", n(*f)),
                (Band::Lowpass, [f]) => format!(".lowpass({}, order = {order}{phase})", n(*f)),
                _ => ".iir(…)".into(),
            }
        }
        Node::Notch { freq, q, .. } => format!(".notch({}, q = {})", n(*freq), n(*q)),
        Node::Car {} => ".car()".into(),
        Node::Cmr {} => ".cmr()".into(),
        Node::Scale { alpha, beta } => format!(".map {{ it * {alpha} + {beta} }}"),
        Node::SubtractBaseline { baseline } => format!(".map {{ it - {baseline} }}"),
        Node::Clamp { min, max } => format!(".map {{ it.coerceIn({min}, {max}) }}"),
        Node::Sos { sections, .. } => format!(".sos(sections = {})", sections.len()),
        Node::Fir { taps, .. } => format!(".fir(taps = {})", taps.len()),
        Node::GaussianSmooth { sigma_samples, .. } => format!(".gaussianSmooth(sigma = {sigma_samples})"),
        Node::Crossings { level, .. } => format!(".crossings(level = {level})"),
        Node::Script { path, .. } => {
            format!(".script({})", path.file_name().map(|n| n.to_string_lossy()).unwrap_or_default())
        }
        Node::Median { width, .. } => format!(".median(width = {width})"),
        Node::TeagerKaiser { .. } => ".teagerKaiser()".into(),
        Node::Rectify {} => ".map { abs(it) }".into(),
        Node::Square {} => ".map { it * it }".into(),
        Node::Sqrt {} => ".map { sqrt(it) }".into(),
        Node::Log10 {} => ".map { log10(abs(it)) }".into(),
        Node::Laplacian { grid: [r, c] } => format!(".laplacian(grid = {r} × {c})"),
        Node::Whiten { fit_s, .. } => format!(".whiten(fit = {fit_s} s)"),
        Node::Resample { up, down, .. } => format!(".resample({up}, {down})"),
        Node::Remap { pairs, path, .. } => match path {
            Some(p) => format!(".remap({:?})", p.display().to_string()),
            None => format!(".remap(pairs = {})", pairs.len()),
        },
        Node::Read { .. } => "flowOf(recording)".into(),
        Node::Write { .. } => ".collect(write)".into(),
        #[cfg(any(test, feature = "test-ops"))]
        Node::TestGain { gain, .. } => format!(".testGain({gain})"),
    }
}

/// `Band-pass 300–6000 Hz · order 3 · zero phase`
pub fn op_summary(node: &Node) -> String {
    let hz = |f: f64| if f >= 1000.0 && f % 1000.0 == 0.0 { format!("{} kHz", f / 1000.0) } else { format!("{f} Hz") };
    match node {
        Node::Iir { band, cutoff, order, mode, .. } => {
            let what = match (band, cutoff.as_slice()) {
                (Band::Bandpass, [lo, hi]) => format!("Band-pass {lo}–{}", hz(*hi)),
                (Band::Bandstop, [lo, hi]) => format!("Band-stop {lo}–{}", hz(*hi)),
                (Band::Highpass, [f]) => format!("High-pass {}", hz(*f)),
                (Band::Lowpass, [f]) => format!("Low-pass {}", hz(*f)),
                (b, _) => format!("{b:?}"),
            };
            let phase = if *mode == Mode::ForwardBackward { "zero phase" } else { "causal" };
            format!("{what} · order {order} · {phase}")
        }
        Node::Notch { freq, q, .. } => format!("Notch {} (Q {q})", hz(*freq)),
        Node::Car {} => "Common average reference".into(),
        Node::Cmr {} => "Common median reference".into(),
        Node::Scale { alpha, beta } => format!("Scale ×{alpha} + {beta}"),
        Node::SubtractBaseline { baseline } => format!("Subtract {baseline}"),
        Node::Clamp { min, max } => format!("Clamp {min}…{max}"),
        Node::Sos { sections, .. } => format!("SOS filter ({} sections)", sections.len()),
        Node::Fir { taps, centered, .. } => {
            format!("FIR ({} taps{})", taps.len(), if *centered { ", centred" } else { "" })
        }
        Node::GaussianSmooth { sigma_samples, .. } => format!("Gaussian smoothing σ {sigma_samples}"),
        Node::Median { width, .. } => format!("Median (width {width})"),
        Node::TeagerKaiser { .. } => "Teager–Kaiser energy".into(),
        Node::Rectify {} => "Rectify |x|".into(),
        Node::Square {} => "Square x²".into(),
        Node::Sqrt {} => "Square root √x".into(),
        Node::Log10 {} => "Log₁₀ |x|".into(),
        Node::Laplacian { grid: [r, c] } => format!("Surface Laplacian, grid {r} × {c}"),
        Node::Whiten { fit_s, chunks, .. } => format!("Whitening (ZCA, fitted on {fit_s} s in {chunks} chunks)"),
        other => crate::chain::op_name(other),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_op_and_preset_is_one_the_spec_takes() {
        for item in families().into_iter().flat_map(|f| f.items) {
            let node: Node = serde_json::from_value(item.node).unwrap_or_else(|e| panic!("{}: {e}", item.title));
            // A new remap has no pairs yet, and says so
            assert!(node.stage().is_ok() || matches!(node, Node::Remap { .. }), "{}", item.title);
            assert_eq!(type_name(&node), item.title);
            let started = template(node.op_name()).unwrap();
            assert_eq!(started.version(), node.newest(), "{}: a new step takes the newest", item.title);
            assert_eq!(started.unpinned(), node);
            assert!(!op_summary(&node).is_empty());
            for (label, p) in presets(&node) {
                let n: Node = serde_json::from_value(p).unwrap_or_else(|e| panic!("{label}: {e}"));
                assert!(n.stage().is_ok(), "{label}");
                assert_eq!(type_name(&n), type_name(&node), "{label} keeps the type");
            }
        }
        assert_eq!(template("iirr"), None);
    }

    #[test]
    fn an_op_reads_as_a_call() {
        let bp: Node =
            serde_json::from_value(json!({"op": "iir", "band": "bandpass", "cutoff": [300.0, 6000.0]})).unwrap();
        assert!(flow_call(&bp).starts_with(".bandpass(300.0, 6000.0, order = "));
        assert_eq!(flow_call(&Node::Cmr {}), ".cmr()");
    }

    #[test]
    fn a_parameter_says_its_least_and_its_unit() {
        assert_eq!((limits("iir", "order").min, limits("iir", "order").unit), (Some(1.0), None));
        assert_eq!(limits("iir", "low_hz").unit, Some("Hz"));
        assert_eq!(limits("scale", "alpha"), Limits::default());
    }
}
