//! The cases: each op of the spec with one or two usual settings, by family (one file of values
//! each). An op with more versions has a case per version, its node saying which (`"version": 2`; one
//! that says none is version 1).

/// One chain and how far its values may be from the ones kept.
pub struct Case {
    pub name: &'static str,
    /// The read node (its file is `in.bin`).
    pub read: &'static str,
    /// The processing nodes, in order.
    pub nodes: &'static [&'static str],
    pub write: &'static str,
    /// As a share of the channel's peak.
    pub tolerance: f64,
}

const READ: &str = r#"{"op": "read", "path": "in.bin"}"#;
const RAW: &str = r#"{"op": "write", "path": "out.bin"}"#;
const EVENTS: &str = r#"{"op": "write", "path": "events.zarr", "format": "events"}"#;

// Tolerances, against `f32`'s 6e-8 rounding of one operation. Machines differ in the vector width of
// the CPU runtime and in the kernel the autotuner picks (another order of the same sums).

/// Values only moved: equal (the room is for the mean and rms, read back from decimals).
const MOVED: f64 = 1e-12;
/// One or two operations per sample: a few roundings.
const POINTWISE: f64 = 5e-7;
/// Sums over channels or a short stencil, and the CPU's own square root and logarithm: tens of
/// roundings.
const SUMS: f64 = 2e-6;
/// Recursive filters carry their rounding on. dspk-ops' accuracy sweep finds them within 6e-6 of the
/// peak of a float64 run up to order 8, so two right answers are within twice that.
const RECURSIVE: f64 = 1.5e-5;
/// A 60 Hz notch at 30 kHz has its poles 2e-4 from the unit circle: its rounding decays slowly.
const NARROW: f64 = 5e-5;
/// A covariance over 3000 samples, its eigenvectors, then a product per sample.
const FITTED: f64 = 2e-5;

const fn case(name: &'static str, nodes: &'static [&'static str], tolerance: f64) -> Case {
    Case { name, read: READ, nodes, write: RAW, tolerance }
}

/// Ops without a case, and why.
pub const NO_CASE: &[(&str, &str)] = &[(
    "script",
    "the numbers are the user's function's, run out of process by Python or rustc; tests/run compares script nodes \
     with their function on the whole recording",
)];

pub const FAMILIES: &[(&str, &[Case])] = &[
    ("ends", ENDS),
    ("pointwise", POINTWISE_CASES),
    ("spatial", SPATIAL),
    ("iir", IIR),
    ("fir", FIR),
    ("non_linear", NON_LINEAR),
    ("resample", RESAMPLE),
    ("events", CROSSINGS),
    #[cfg(feature = "test-ops")]
    ("test_ops", TEST_OPS),
];

/// The op with two versions: each keeps its numbers.
#[cfg(feature = "test-ops")]
const TEST_OPS: &[Case] = &[
    case("version_1", &[r#"{"op": "test_gain", "gain": 0.5, "version": 1}"#], MOVED),
    case("version_2", &[r#"{"op": "test_gain", "gain": 0.5, "version": 2}"#], MOVED),
];

/// The two ends: channels and a range picked by the read, the Zarr write (the other cases write raw).
const ENDS: &[Case] = &[
    Case {
        name: "read_channels_and_range",
        read: r#"{"op": "read", "path": "in.bin", "channels": [3, 0, 2], "start": 500, "stop": 5501}"#,
        nodes: &[],
        write: RAW,
        tolerance: MOVED,
    },
    Case {
        name: "write_zarr",
        read: READ,
        nodes: &[r#"{"op": "scale", "alpha": 0.5}"#],
        write: r#"{"op": "write", "path": "out.zarr", "format": "zarr", "chunk_samples": 777}"#,
        tolerance: MOVED,
    },
];

const POINTWISE_CASES: &[Case] = &[
    case("scale", &[r#"{"op": "scale", "alpha": 0.195}"#], POINTWISE),
    case("scale_and_offset", &[r#"{"op": "scale", "alpha": -2.34, "beta": 12.5}"#], POINTWISE),
    case("subtract_baseline", &[r#"{"op": "subtract_baseline", "baseline": 20.3}"#], POINTWISE),
    case("clamp", &[r#"{"op": "clamp", "min": -150.0, "max": 90.5}"#], POINTWISE),
    case("rectify", &[r#"{"op": "rectify"}"#], POINTWISE),
    case("square", &[r#"{"op": "square"}"#], POINTWISE),
    case("sqrt", &[r#"{"op": "sqrt"}"#], SUMS),
    case("log10", &[r#"{"op": "log10"}"#], SUMS),
];

const SPATIAL: &[Case] = &[
    case("car", &[r#"{"op": "car"}"#], SUMS),
    case("cmr_even", &[r#"{"op": "cmr"}"#], POINTWISE),
    Case {
        read: r#"{"op": "read", "path": "in.bin", "channels": [0, 1, 3]}"#,
        ..case("cmr_odd", &[r#"{"op": "cmr"}"#], POINTWISE)
    },
    case("laplacian_square", &[r#"{"op": "laplacian", "grid": [2, 2]}"#], SUMS),
    case("laplacian_row", &[r#"{"op": "laplacian", "grid": [1, 4]}"#], SUMS),
    case("whiten", &[r#"{"op": "whiten", "fit_s": 0.1, "chunks": 2}"#], FITTED),
    case(
        "whiten_filtered",
        &[
            r#"{"op": "iir", "band": "highpass", "cutoff": [300.0], "order": 3}"#,
            r#"{"op": "whiten", "epsilon": 1.0, "fit_s": 0.1, "chunks": 2}"#,
        ],
        FITTED,
    ),
    case(
        "remap_in_the_read",
        &[r#"{"op": "remap", "pairs": [{"from": 2, "to": 0}, {"from": 0, "to": 1}, {"from": 3, "to": 2}]}"#],
        MOVED,
    ),
    case(
        "remap_after_the_ops",
        &[
            r#"{"op": "car"}"#,
            r#"{"op": "remap", "base": 1, "pairs": [{"from": 4, "to": 1}, {"from": 2, "to": 2, "name": "B"}]}"#,
        ],
        SUMS,
    ),
    // A reorder between two ops runs on the device; the Laplacian sees the new neighbours
    case(
        "remap_between_ops",
        &[
            r#"{"op": "subtract_baseline", "baseline": 20.0}"#,
            r#"{"op": "remap", "pairs": [{"from": 2, "to": 0}, {"from": 0, "to": 1}, {"from": 3, "to": 2}, {"from": 1, "to": 3}]}"#,
            r#"{"op": "laplacian", "grid": [1, 4]}"#,
        ],
        SUMS,
    ),
];

const IIR: &[Case] = &[
    case("highpass", &[r#"{"op": "iir", "band": "highpass", "cutoff": [300.0]}"#], RECURSIVE),
    case("lowpass", &[r#"{"op": "iir", "band": "lowpass", "cutoff": [1000.0], "order": 4}"#], RECURSIVE),
    case("bandpass", &[r#"{"op": "iir", "band": "bandpass", "cutoff": [300.0, 6000.0], "order": 3}"#], RECURSIVE),
    case("bandstop", &[r#"{"op": "iir", "band": "bandstop", "cutoff": [900.0, 1100.0], "order": 2}"#], RECURSIVE),
    case(
        "chebyshev1",
        &[
            r#"{"op": "iir", "band": "bandpass", "cutoff": [300.0, 6000.0], "order": 4, "design": "chebyshev1", "ripple_db": 0.5}"#,
        ],
        RECURSIVE,
    ),
    case(
        "bessel",
        &[r#"{"op": "iir", "band": "lowpass", "cutoff": [2000.0], "order": 4, "design": "bessel"}"#],
        RECURSIVE,
    ),
    case(
        "highpass_forward",
        &[r#"{"op": "iir", "band": "highpass", "cutoff": [300.0], "mode": "forward"}"#],
        RECURSIVE,
    ),
    case(
        "lowpass_forward_steady_state",
        &[
            r#"{"op": "iir", "band": "lowpass", "cutoff": [1000.0], "order": 4, "mode": "forward", "start": "steady_state"}"#,
        ],
        RECURSIVE,
    ),
    case("notch", &[r#"{"op": "notch", "freq": 60.0, "q": 30.0}"#], NARROW),
    case("notch_forward", &[r#"{"op": "notch", "freq": 60.0, "q": 30.0, "mode": "forward"}"#], NARROW),
    case("sos", &[SOS], RECURSIVE),
    case("sos_forward", &[SOS_FORWARD], RECURSIVE),
];

/// `scipy.signal.butter(2, [300, 6000], "bandpass", fs=30000, output="sos")`, to 12 decimals.
const SOS: &str = r#"{"op": "sos", "sections": [[0.190616600097, 0.381233200195, 0.190616600097, 1.0, -0.423531164568, 0.225709867542], [1.0, -2.0, 1.0, 1.0, -1.911551237508, 0.915653300483]]}"#;
const SOS_FORWARD: &str = r#"{"op": "sos", "mode": "forward", "sections": [[0.190616600097, 0.381233200195, 0.190616600097, 1.0, -0.423531164568, 0.225709867542], [1.0, -2.0, 1.0, 1.0, -1.911551237508, 0.915653300483]]}"#;

const FIR: &[Case] = &[
    case("fir", &[TAPS], SUMS),
    case("fir_centered", &[TAPS_CENTERED], SUMS),
    case("gaussian_smooth", &[r#"{"op": "gaussian_smooth", "sigma_samples": 3.0}"#], SUMS),
    case("gaussian_smooth_zeros", &[r#"{"op": "gaussian_smooth", "sigma_samples": 8.0, "edge": "zeros"}"#], SUMS),
];

/// `scipy.signal.firwin(15, 0.2)`.
const TAPS: &str = r#"{"op": "fir", "taps": [-0.00359166, -0.00406440, 0.00000000, 0.02125070, 0.06729153, 0.12992020, 0.18538176, 0.20762372, 0.18538176, 0.12992020, 0.06729153, 0.02125070, 0.00000000, -0.00406440, -0.00359166]}"#;
const TAPS_CENTERED: &str = r#"{"op": "fir", "centered": true, "edge": "reflect", "taps": [-0.00359166, -0.00406440, 0.00000000, 0.02125070, 0.06729153, 0.12992020, 0.18538176, 0.20762372, 0.18538176, 0.12992020, 0.06729153, 0.02125070, 0.00000000, -0.00406440, -0.00359166]}"#;

const NON_LINEAR: &[Case] = &[
    case("median", &[r#"{"op": "median", "width": 5}"#], POINTWISE),
    case("median_wide", &[r#"{"op": "median", "width": 11, "edge": "reflect"}"#], POINTWISE),
    case("teager_kaiser", &[r#"{"op": "teager_kaiser"}"#], POINTWISE),
    case("teager_kaiser_zeros", &[r#"{"op": "teager_kaiser", "edge": "zeros"}"#], POINTWISE),
];

const RESAMPLE: &[Case] = &[
    case("down", &[r#"{"op": "resample", "up": 1, "down": 3}"#], SUMS),
    case("up_and_down", &[r#"{"op": "resample", "up": 2, "down": 3, "beta": 8.0, "edge": "odd"}"#], SUMS),
    case("up", &[r#"{"op": "resample", "up": 2, "down": 1}"#], SUMS),
];

/// On the stored whole numbers, so no rounding can move an event.
const CROSSINGS: &[Case] = &[
    Case {
        write: EVENTS,
        ..case("rising", &[r#"{"op": "crossings", "level": 180.0, "release": 100.0, "refractory_ms": 2.0}"#], POINTWISE)
    },
    Case {
        write: EVENTS,
        ..case(
            "falling",
            &[r#"{"op": "crossings", "level": -260.0, "release": -200.0, "direction": "falling"}"#],
            POINTWISE,
        )
    },
    Case {
        write: EVENTS,
        ..case(
            "both",
            &[r#"{"op": "crossings", "level": 200.0, "release": 150.0, "direction": "both", "min_duration_ms": 0.1}"#],
            POINTWISE,
        )
    },
];
