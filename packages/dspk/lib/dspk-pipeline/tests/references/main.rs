//! The numbers every op of the pipeline spec gives, against values kept in `data/`: moving code from
//! one layer to another must not change them. A small recording (4 channels, 6000 samples, int16)
//! runs through each case of [`cases`] on the CPU runtime, in windows, as a batch run does; a few
//! sampled values and each channel's summary are compared within the case's tolerance.
//!
//! When a change of numbers is meant: raise the op's version (`Node::version`, src/spec/mod.rs), then
//! write the values again and commit them:
//!
//! ```text
//! DSPK_WRITE_REFERENCES=1 cargo test -p dspk-pipeline --test references
//! ```

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use dspk_ops::base::{MemoryOrder, MemoryRecording, SampleFormat};
use dspk_pipeline::{Node, PipelineSpec};
use serde_json::{Value, json};

mod cases;
mod reference;

use cases::{Case, FAMILIES, NO_CASE};
use reference::{REWRITE, Reference};

/// Set to `1`: the values are written instead of compared.
const WRITE_ENV: &str = "DSPK_WRITE_REFERENCES";

const RATE: f64 = 30_000.0;
const CHANNELS: usize = 4;
const SAMPLES: usize = 6_000;
/// Three windows, the last one short: the seams between windows are in the values too.
const CHUNK: usize = 2_500;

/// A triangle wave of `period` samples between `-amp` and `amp`, in whole numbers.
fn triangle(at: usize, period: usize, amp: i64) -> i64 {
    let (at, period) = ((at % period) as i64, period as i64);
    amp * ((4 * at - 2 * period).abs() - period) / period
}

/// The recording: 50 Hz on every channel, 400·(c + 1) Hz, noise, spikes of -300 and an offset of 20.
/// Whole numbers only, so it is the same on every machine.
fn recording() -> MemoryRecording {
    let value = |c: usize, i: usize| {
        let noise = i64::from(((i * CHANNELS + c) as u32).wrapping_mul(2_654_435_761) >> 24) - 128;
        let spike = if (i + 211 * c) % (701 + 97 * c) < 8 { -300 } else { 0 };
        20 + triangle(i, 600, 100) + triangle(i * (c + 1), 75, 100) + noise / 4 + spike
    };
    let data = (0..CHANNELS).flat_map(|c| (0..SAMPLES).map(move |i| value(c, i) as f32)).collect();
    MemoryRecording::new("reference", data, CHANNELS, RATE).unwrap()
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("dspk_references_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// The case's nodes as the spec has them: the read, the ops, the write.
fn chain(case: &Case) -> Vec<Value> {
    [case.read]
        .iter()
        .chain(case.nodes)
        .chain([&case.write])
        .map(|node| serde_json::from_str(node).unwrap_or_else(|e| panic!("{}: {node}: {e}", case.name)))
        .collect()
}

/// Runs `case` on the CPU runtime.
fn run(family: &str, case: &Case) -> Reference {
    let dir = scratch(&format!("{family}_{}", case.name));
    dspk::io::write_raw(
        &recording(),
        &dir.join("in.bin"),
        SampleFormat::I16,
        MemoryOrder::TimeMajor,
        1.0,
        SAMPLES,
        |_, _| {},
    )
    .unwrap();
    let chain = chain(case);
    let id = |i: usize| format!("n{i}");
    let nodes: serde_json::Map<String, Value> = chain.iter().enumerate().map(|(i, n)| (id(i), n.clone())).collect();
    let edges: Vec<[String; 2]> = (1..chain.len()).map(|i| [id(i - 1), id(i)]).collect();
    let spec = json!({
        "dspk_pipeline": 1, "nodes": nodes, "edges": edges,
        "execution": {"chunk_samples": CHUNK, "runtime": "cpu"}
    });
    let spec = PipelineSpec::from_json(&spec.to_string()).unwrap_or_else(|e| panic!("{}: {e}", case.name));
    let versions: BTreeMap<String, u32> =
        spec.nodes.values().map(|n| (dspk_pipeline::chain::op_name(n), n.version())).collect();
    let mut reports = dspk_pipeline::run(&spec, &dir).unwrap_or_else(|e| panic!("{}: {e}", case.name));
    let report = reports.remove(0);
    let events = spec.nodes.values().any(|n| matches!(n, Node::Crossings { .. }));
    let rows = if events { read_events(&report.output) } else { read_signal(&report.output) };
    std::fs::remove_dir_all(&dir).unwrap();
    Reference::of(chain, versions, report.sample_rate_hz, &rows)
}

/// The channels of the recording at `path`.
fn read_signal(path: &Path) -> Vec<Vec<f32>> {
    let rec = dspk::io::open(path).unwrap();
    let samples = rec.info().samples;
    (0..rec.info().channel_count())
        .map(|c| {
            let mut row = vec![0.0f32; samples as usize];
            rec.read(&[c], 0..samples, &mut row).unwrap();
            row
        })
        .collect()
}

/// The events at `path` as rows, one column per event: channel, onset, offset (-1: none), the
/// peak's sample, the peak. Samples are below 2^24, so exact in `f32`.
fn read_events(path: &Path) -> Vec<Vec<f32>> {
    let (events, _, _) = dspk_pipeline::read_events_zarr(path).unwrap();
    vec![
        events.iter().map(|e| e.channel as f32).collect(),
        events.iter().map(|e| e.onset as f32).collect(),
        events.iter().map(|e| e.offset.map_or(-1.0, |o| o as f32)).collect(),
        events.iter().map(|e| e.peak_sample as f32).collect(),
        events.iter().map(|e| e.peak_value).collect(),
    ]
}

/// Every case of `family` against `data/<family>.json`, or that file written.
fn check(family: &str) {
    let (_, cases) = FAMILIES.iter().find(|(name, _)| *name == family).expect("a family of cases.rs");
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/references/data").join(format!("{family}.json"));
    let got: BTreeMap<String, Reference> = cases.iter().map(|c| (c.name.to_string(), run(family, c))).collect();
    assert_eq!(got.len(), cases.len(), "{family}: two cases have one name");
    if std::env::var(WRITE_ENV).is_ok_and(|v| v == "1") {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, reference::to_text(&got)).unwrap();
        eprintln!("written: {}", path.display());
        return;
    }
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("{}: {e}\nNo reference values: write them with\n  {REWRITE}", path.display()));
    let want: BTreeMap<String, Reference> =
        serde_json::from_str(&text).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let mut wrong = Vec::new();
    for case in *cases {
        match want.get(case.name) {
            Some(reference) => {
                wrong.extend(got[case.name].differences(reference, case.tolerance).into_iter().map(|d| {
                    let ops: Vec<&str> = reference.versions.keys().map(String::as_str).collect();
                    format!("{} ({}): {d}", case.name, ops.join(", "))
                }));
            }
            None => wrong.push(format!("{}: no reference values yet", case.name)),
        }
    }
    wrong.extend(want.keys().filter(|k| !got.contains_key(*k)).map(|k| format!("{k}: in the file, no such case")));
    assert!(
        wrong.is_empty(),
        "{family}: not the reference values\n  {}\n\nA move of code must keep them. If the change of numbers is \
         meant: raise the op's version (Node::version in packages/dspk/lib/dspk-pipeline/src/spec/mod.rs), then \
         write the references again and commit them:\n  {REWRITE}",
        wrong.join("\n  ")
    );
}

#[test]
fn reference_ends() {
    check("ends");
}

#[test]
fn reference_pointwise() {
    check("pointwise");
}

#[test]
fn reference_spatial() {
    check("spatial");
}

#[test]
fn reference_iir() {
    check("iir");
}

#[test]
fn reference_fir() {
    check("fir");
}

#[test]
fn reference_non_linear() {
    check("non_linear");
}

#[test]
fn reference_resample() {
    check("resample");
}

#[test]
fn reference_events() {
    check("events");
}

/// Every op the spec knows (its JSON Schema lists them) has a case, or a reason for having none.
#[test]
fn reference_cases_cover_every_op() {
    let schema: Value = serde_json::from_str(&PipelineSpec::json_schema()).unwrap();
    let ops: BTreeSet<String> = schema["$defs"]["Node"]["oneOf"]
        .as_array()
        .expect("the schema's list of nodes")
        .iter()
        .map(|node| node["properties"]["op"]["const"].as_str().expect("a node's op").to_string())
        .collect();
    let covered: BTreeSet<String> = FAMILIES
        .iter()
        .flat_map(|(_, cases)| cases.iter())
        .flat_map(chain)
        .map(|node| node["op"].as_str().expect("a node's op").to_string())
        .collect();
    let without: BTreeSet<String> = NO_CASE.iter().map(|(op, _)| op.to_string()).collect();
    let missing: Vec<&String> = ops.iter().filter(|op| !covered.contains(*op) && !without.contains(*op)).collect();
    assert!(
        missing.is_empty(),
        "ops without reference values: {missing:?}\nAdd a case to tests/references/cases.rs, then write its values \
         with\n  {REWRITE}"
    );
    let stale: Vec<&String> = without.iter().filter(|op| !ops.contains(*op) || covered.contains(*op)).collect();
    assert!(stale.is_empty(), "NO_CASE names ops that are gone or have a case: {stale:?}");
}
