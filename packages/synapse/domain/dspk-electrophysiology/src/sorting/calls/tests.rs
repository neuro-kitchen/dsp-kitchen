//! From a raw recording to a curated sorting with no window: every call a client's, the sorter a
//! stand-in, the processing on the CPU.

use std::os::unix::fs::symlink;

use dspk::io::write_raw;
use dspk_core::Core;
use dspk_ops::base::{MemoryOrder, SampleFormat};
use kitchen_client::{Answer, Change, Request, RunState, Runtime as _, Watched};
use kitchen_contract::{RunRecord, RunStatus};

use super::*;
use crate::curation::testing::{ana, recording, write_sorting};
use crate::plug::Synapse;
use crate::sorting::describe::parse_describe;

const SCRIPT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fake-sorter.sh");

/// The stand-in, in a folder of its own.
struct Fake(PathBuf);

impl Programs for Fake {
    fn describe(&self) -> Result<Described, String> {
        let params = json!([
            { "name": "threshold", "flag": "--threshold", "help": "In deviations", "default": 6.0 },
            { "name": "probe_file", "flag": "--probe-file", "help": "", "default": null },
        ]);
        let about = json!({ "interface": 1, "version": "1", "sorters": [
            { "name": "fake", "title": "Fake", "input": "processed", "parameters": params },
            { "name": "fakeraw", "title": "Fake, raw", "input": "raw", "parameters": params },
        ] });
        parse_describe(self.0.join("sorter"), &about)
    }

    fn program(&self, _: &str) -> Option<PathBuf> {
        Some(self.0.join("sorter"))
    }
}

/// A folder with `rec.bin`, and beside it (not in it) the stand-in.
struct Work {
    dir: PathBuf,
    core: Core,
}

impl Drop for Work {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

impl Work {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("dspk_sorting_{name}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("work")).unwrap();
        std::fs::create_dir_all(dir.join("program")).unwrap();
        let dir = dir.canonicalize().unwrap();
        let (rec, signal) = (dir.join("work/rec.bin"), recording());
        write_raw(&*signal, &rec, SampleFormat::F32, MemoryOrder::ChannelMajor, 1.0, 10_000, |_, _| {}).unwrap();
        symlink(SCRIPT, dir.join("program/sorter")).unwrap();
        write_sorting(&dir.join("program/made.sorting.zarr"), 0);
        let synapse = Synapse::with_programs(Arc::new(Fake(dir.join("program"))));
        let core = Core::new(&dir.join("work"), vec![Arc::new(synapse)]).unwrap();
        Self { dir, core }
    }

    fn call(&self, method: &str, body: Value) -> Reply<Value> {
        let request = Request::AppCall { method: method.into(), body };
        match self.core.local().call_from_client(&ana(), request)? {
            Answer::AppAnswer { body } => Ok(body),
            other => panic!("{other:?}"),
        }
    }

    fn refused(&self, method: &str, body: Value) -> String {
        self.call(method, body).unwrap_err().to_string()
    }

    fn client(&self, request: Request) -> Reply<Answer> {
        self.core.local().call_from_client(&ana(), request)
    }

    fn edit(&self, doc: &str, edits: Vec<Value>) -> Vec<Value> {
        match self.client(Request::DocApply { doc: doc.into(), edits, if_revision: None }).unwrap() {
            Answer::Applied { made, .. } => made,
            other => panic!("{other:?}"),
        }
    }

    fn open(&self, kind: &str, path: &str) -> String {
        match self.client(Request::DocOpen { kind: kind.into(), path: path.into() }).unwrap() {
            Answer::Doc { state } => state.info.doc,
            other => panic!("{other:?}"),
        }
    }

    /// The record of a run, once it ended; `on` is told whether it runs.
    fn ended(&self, run: &Value, mut on: impl FnMut()) -> RunRecord {
        let watched = Watched { runs: vec![run.as_str().unwrap().into()], ..Default::default() };
        let events = self.core.local().subscribe_from_client(&ana(), watched).unwrap();
        while let Some(event) = events.recv() {
            match event.change {
                Change::Run { state: RunState::Ended { record }, .. } => return *record,
                Change::Run { state: RunState::Running { done, .. }, .. } if done > 0 => on(),
                _ => {}
            }
        }
        panic!("nobody told how it ended")
    }

    fn sorted(&self, body: Value) -> RunRecord {
        let run = self.call(START, body).unwrap()["run"].clone();
        self.ended(&run, || {})
    }

    fn args(&self) -> String {
        std::fs::read_to_string(self.dir.join("program/args")).unwrap().replace('\n', " ")
    }
}

#[test]
fn a_recording_becomes_a_curated_sorting_with_no_window() {
    let work = Work::new("whole");
    let raw = std::fs::read(work.dir.join("work/rec.bin")).unwrap();
    let doc = work.open("session", ".");
    let view = json!({ "command": "open_view", "recording": { "path": "rec.bin" } });
    let step = |op: &str, params: Value| json!({ "command": "add_step", "view": "v1", "op": op, "params": params });
    let band = step("iir", json!({ "low_hz": 300, "high_hz": 6000 }));
    assert_eq!(work.edit(&doc, vec![view, band])[1], json!({ "step": "iir" }));

    let there = work.call(SORTERS_CALL, json!({})).unwrap();
    assert_eq!((&there["sorters"][0]["name"], &there["sorters"][0]["installed"]), (&json!("fake"), &json!(true)));
    assert_eq!(there["sorters"][0]["parameters"]["threshold"]["default"], 6.0);
    assert!(there["sorters"].as_array().unwrap().iter().any(|s| s["name"] == "kilosort4" && s["installed"] == false));

    let body = json!({ "sorter": "fake", "doc": doc, "parameters": { "threshold": 5 }, "device": "cpu" });
    let record = work.sorted(body.clone());
    assert_eq!(record.status, RunStatus::Succeeded, "{record:?}");
    assert_eq!((&record.metrics["units"], &record.metrics["spikes"]), (&json!(3), &json!(19)));
    let sorting = record.metrics["sorting"].as_str().unwrap().to_string();
    assert!(sorting.starts_with("results/rec.v1.processed.fake."), "{sorting}");
    // The program the core is in shows what the sorter says too
    let (told, _) = work.core.local().told(&record.run, 0);
    assert!(told.iter().any(|t| matches!(t, Told::Stage { step: 1, .. })), "{told:?}");
    let args = work.args();
    assert!(args.starts_with("--progress json --runtime cpu fake ") && args.contains("--threshold 5"), "{args}");
    assert!(args.contains("results/rec.v1.processed.zarr -o "), "it reads what the steps give: {args}");
    assert_eq!(std::fs::read(work.dir.join("work/rec.bin")).unwrap(), raw, "the recording is only read");

    // The view shows it, unsaved until somebody saves
    let Answer::Doc { state } = work.client(Request::DocGet { doc: doc.clone() }).unwrap() else { panic!() };
    let kept = &state.body["views"][0]["plugins"][PLUGIN];
    let whole = json!(work.dir.join("work").join(&sorting));
    assert_eq!((&kept["sorting"], &kept["runs"]), (&whole, &json!([whole])));
    assert!(work.refused(START, body.clone()).contains("sorted this part already"));

    let listed = work.call(LIST, json!({ "recording": "rec.bin" })).unwrap();
    let listed = &listed["sortings"][0];
    assert_eq!(
        (&listed["path"], &listed["sorter"], &listed["recording"]),
        (&json!(sorting), &json!("fake"), &json!("rec.bin"))
    );
    assert_eq!((&listed["changed"], &listed["input"]), (&json!({ "threshold": "5" }), &json!("processed")));

    // Curated, and compared with the sorting as another run left it
    let curation = work.open("curation", &sorting);
    assert_eq!(work.edit(&curation, vec![json!({ "op": "merge", "units": [0, 1] })]), [json!({ "unit": 3 })]);
    write_sorting(&work.dir.join("work/results/rec.other.sorting.zarr"), 0);
    let ask = json!({ "a": sorting, "b": "results/rec.other.sorting.zarr" });
    let compared = work.call(COMPARE, ask).unwrap();
    assert_eq!(
        (&compared["a"]["units"], &compared["b"]["units"], &compared["agreeing"]),
        (&json!(2), &json!(3), &json!(1))
    );
    assert_eq!(compared["matches"][0], json!({ "a": 2, "b": 2, "agreement": 1.0 }));
    for doc in [&curation, &doc] {
        work.client(Request::DocSave { doc: doc.clone() }).unwrap();
    }
    let listed = work.call(LIST, Value::Null).unwrap();
    let curated: Vec<_> = listed["sortings"].as_array().unwrap().iter().map(|s| s["curated"] == true).collect();
    assert_eq!(curated.iter().filter(|c| **c).count(), 1, "{listed}");
    assert!(work.dir.join("work/.dspk/session.json").is_file() && work.dir.join("work/project.dspk.json").is_file());

    // Other steps than its processed copy has: not sorted from the old one
    work.edit(&doc, vec![step("car", json!({}))]);
    let mut again = body;
    again["again"] = json!(true);
    assert!(work.refused(START, again).contains("other steps"));
}

#[test]
fn a_sort_that_cannot_be_is_refused_with_what_can() {
    let work = Work::new("refused");
    let ask = |more: Value| {
        let mut body = json!({ "sorter": "fakeraw", "recording": "rec.bin", "device": "cpu" });
        body.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
        work.refused(START, body)
    };
    assert!(ask(json!({ "sorter": "other" })).contains("fake, fakeraw"));
    assert!(ask(json!({ "parameters": { "size": 1 } })).contains("It has threshold, probe_file"));
    assert!(ask(json!({ "parameters": { "threshold": "high" } })).contains("threshold is a number"));
    assert!(ask(json!({ "parameters": { "probe_file": "/etc/hosts" } })).contains("outside"));
    assert!(ask(json!({ "parameters": { "probe_file": "--output" } })).contains("dash"));
    assert!(ask(json!({ "probe": "mine" })).contains("neuropixels1"));
    assert!(ask(json!({ "device": "abacus" })).contains("cpu"));
    assert!(ask(json!({ "start_sec": -1 })).contains("0 or more"));
    assert!(ask(json!({ "source": "other" })).contains("no signal"));
    assert!(ask(json!({ "recording": "../rec.bin" })).contains("outside"));
    assert!(ask(json!({ "doc": "x" })).contains("say what to sort"));
    assert!(!work.dir.join("program/args").exists(), "nothing was started");
}

#[test]
fn a_sort_is_cancelled_and_one_that_fails_says_why() {
    let work = Work::new("ends");
    let body = json!({ "sorter": "fakeraw", "recording": "rec.bin", "start_sec": 0.5, "device": "cpu" });
    std::fs::write(work.dir.join("program/slow"), "").unwrap();
    let run = work.call(START, body.clone()).unwrap()["run"].clone();
    let stop = || drop(work.client(Request::RunCancel { run: run.as_str().unwrap().into() }));
    assert_eq!(work.ended(&run, stop).status, RunStatus::Cancelled);
    let left = || std::fs::read_dir(work.dir.join("work/results")).unwrap().count();
    assert_eq!(left(), 0, "a stopped sort leaves no sorting");

    std::fs::remove_file(work.dir.join("program/slow")).unwrap();
    std::fs::write(work.dir.join("program/broken"), "").unwrap();
    let failed = work.sorted(body.clone()).status;
    assert_eq!(failed, RunStatus::Failed { why: "no probe".into() });

    std::fs::remove_file(work.dir.join("program/broken")).unwrap();
    let record = work.sorted(body);
    assert_eq!(record.status, RunStatus::Succeeded, "{record:?}");
    let sorting = work.dir.join("work").join(record.metrics["sorting"].as_str().unwrap());
    // Its times count from the recording's start
    let first = SortingData::load(&sorting).unwrap().times[0];
    assert_eq!(first, 15_000 + 1000);
}
