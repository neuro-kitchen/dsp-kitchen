//! What a run was asked to do, kept in its sorting (`dspk-run.json`): an id (the UTC date-time it
//! started), the sorter and its programs' version, the recording and the part sorted, the probe,
//! what it read (raw or processed), the device, and every parameter with its value, its default
//! and whether it was changed. Code shows it; Sort can take its parameters for the next run.
//! Written beside the sorter's own files, never over the recording.

use std::path::{Path, PathBuf};

use dspk_session::form::Form;
use serde_json::{Value, json};

use super::describe::Described;
use super::request::{Parameter, SortInput, SortRequest};

/// The file in a `.sorting.zarr` folder.
pub const FILE: &str = "dspk-run.json";

/// The form of the record, and its field.
pub const RUN_VERSION: u32 = 1;
const VERSION_FIELD: &str = "dspk_run";
const RUN_FORM: Form = Form { what: "a run's record", field: VERSION_FIELD, version: RUN_VERSION, steps: &[] };

/// One parameter as the run had it.
pub struct ParamValue {
    pub name: String,
    /// Its value (the default when unchanged).
    pub value: String,
    pub default: String,
    pub changed: bool,
}

/// What a run is asked to do (built when it starts; written when it is done).
pub struct RunRecord {
    pub started_unix: u64,
    pub sorter: String,
    pub programs_version: String,
    pub programs: Vec<PathBuf>,
    /// The program that ran the sorter, and its SHA-256 and size once known.
    pub program: Option<PathBuf>,
    pub program_sha256: Option<(String, u64)>,
    pub recording: PathBuf,
    /// The recording's size and quick fingerprint ([`dspk_hub::quick_sha256`]), once known.
    pub recording_id: Option<(u64, String)>,
    pub source: Option<String>,
    pub start_sec: Option<f64>,
    pub duration_sec: Option<f64>,
    pub probe: String,
    pub raw_input: bool,
    /// The processed copy it read, when it did not read the recording as stored.
    pub processed: Option<PathBuf>,
    pub device: String,
    pub params: Vec<ParamValue>,
}

impl RunRecord {
    /// The record of `request`, started at `started_unix`: every parameter of its sorter as
    /// `described`, with the values the request changes. `device`: the one the interface computes
    /// on, as it names it.
    pub fn of(request: &SortRequest, described: &Described, started_unix: u64, device: String) -> Self {
        let params = described
            .sorters
            .iter()
            .find(|s| s.name == request.sorter)
            .map(|s| s.params.as_slice())
            .unwrap_or_default();
        Self {
            started_unix,
            sorter: request.sorter.clone(),
            programs_version: described.version.clone(),
            programs: described.programs.clone(),
            program: super::programs::locate(&request.sorter),
            program_sha256: None,
            recording: request.recording.clone(),
            recording_id: None,
            source: request.source.clone(),
            start_sec: request.start_sec,
            duration_sec: request.duration_sec,
            probe: request.probe_label().to_string(),
            raw_input: request.input == SortInput::Raw,
            processed: match &request.input {
                SortInput::Raw => None,
                SortInput::Processed(copy) => Some(copy.clone()),
            },
            device,
            params: params
                .iter()
                .map(|p| {
                    let flag = Parameter::new(&p.flag, "").flag;
                    let changed = request.parameters.iter().find(|c| c.flag == flag).map(|c| c.value.clone());
                    ParamValue {
                        name: p.name.clone(),
                        changed: changed.is_some(),
                        value: changed.unwrap_or_else(|| p.default.clone()),
                        default: p.default.clone(),
                    }
                })
                .collect(),
        }
    }

    /// The record as JSON.
    pub fn to_json(&self) -> Value {
        let when = dspk_ops::base::time::wall::rfc3339_utc(self.started_unix);
        json!({
            VERSION_FIELD: RUN_VERSION,
            "id": when,
            "sorter": self.sorter,
            "programs": { "version": self.programs_version, "paths": self.programs },
            "program": {
                "path": self.program,
                "sha256": self.program_sha256.as_ref().map(|(h, _)| h),
                "bytes": self.program_sha256.as_ref().map(|(_, n)| n),
            },
            "recording": {
                "path": self.recording,
                "source": self.source,
                "bytes": self.recording_id.as_ref().map(|(n, _)| n),
                "quick_sha256": self.recording_id.as_ref().map(|(_, h)| h),
            },
            "part": {
                "start_sec": self.start_sec.unwrap_or(0.0),
                "end_sec": self.duration_sec.map(|d| self.start_sec.unwrap_or(0.0) + d),
            },
            "probe": self.probe,
            "input": if self.raw_input { "raw" } else { "processed" },
            "steps": self.processed.as_deref().map(steps_of),
            "device": self.device,
            "changed": self.params.iter().filter(|p| p.changed).map(|p| (p.name.clone(), Value::from(p.value.clone()))).collect::<serde_json::Map<_, _>>(),
            "parameters": self.params.iter().map(|p| json!({
                "name": p.name, "value": p.value, "default": p.default, "changed": p.changed,
            })).collect::<Vec<_>>(),
        })
    }

    /// Writes the record into `sorting` (a folder; nothing when it is not one, e.g. a server's).
    pub fn write(&self, sorting: &Path) -> std::io::Result<()> {
        if !sorting.is_dir() {
            return Ok(());
        }
        RUN_FORM.may_replace(&sorting.join(FILE)).map_err(std::io::Error::other)?;
        let text = serde_json::to_string_pretty(&self.to_json()).map_err(std::io::Error::other)?;
        std::fs::write(sorting.join(FILE), text + "\n")
    }

    /// Writes the record into `sorting` with its program's SHA-256 (read from the file, a few
    /// hundred MB: call it off the UI thread). Problems are logged.
    #[cfg(not(target_family = "wasm"))]
    pub fn write_identified(mut self, sorting: &Path) {
        if let Some(p) = &self.program {
            match dspk_hub::compute_file_sha256(p) {
                Ok(h) => self.program_sha256 = Some(h),
                Err(e) => tracing::warn!("{}: {e:#}", p.display()),
            }
        }
        match dspk_hub::quick_sha256(&self.recording) {
            Ok(id) => self.recording_id = Some(id),
            Err(e) => tracing::warn!("{}: {e}", self.recording.display()),
        }
        if let Err(e) = self.write(sorting) {
            tracing::warn!("{}: the run's parameters were not kept: {e}", sorting.display());
        }
    }
}

/// The steps of the processed copy `written`, each with the version it was computed with.
#[cfg(not(target_family = "wasm"))]
fn steps_of(written: &Path) -> Vec<Value> {
    dspk_session::results::steps_of(written)
}

/// Nothing is sorted in a browser.
#[cfg(target_family = "wasm")]
fn steps_of(_: &Path) -> Vec<Value> {
    Vec::new()
}

/// The record in `text`, of this form or an older one; `None`: a newer program's (told in the log:
/// its fields would be misread), or no record.
pub fn parse(text: &str) -> Option<Value> {
    let mut record: Value = serde_json::from_str(text).ok()?;
    // One that says no form was written by hand or by another tool, in the first one
    record.as_object_mut()?.entry(VERSION_FIELD).or_insert(json!(1));
    match RUN_FORM.upgrade(&mut record) {
        Ok(()) => Some(record),
        Err(e) => {
            tracing::warn!("{e}");
            None
        }
    }
}

/// The recording run `sorting` was made from, as its record names it.
pub fn recording(sorting: &Path) -> Option<PathBuf> {
    let v = parse(&read(sorting)?)?;
    v.pointer("/recording/path")?.as_str().map(PathBuf::from)
}

/// Which signal of the recording run `sorting` read, when its record names one.
pub fn source(sorting: &Path) -> Option<String> {
    let v = parse(&read(sorting)?)?;
    v.pointer("/recording/source")?.as_str().map(str::to_string)
}

/// The record kept in `sorting`, as text (none: a run made before records, or elsewhere).
pub fn read(sorting: &Path) -> Option<String> {
    std::fs::read_to_string(sorting.join(FILE)).ok()
}

/// The sorter of the record in `sorting`.
pub fn sorter(sorting: &Path) -> Option<String> {
    let v = parse(&read(sorting)?)?;
    v["sorter"].as_str().map(str::to_string)
}

/// The changed parameters of the record in `sorting`: (name, value).
pub fn changed(sorting: &Path) -> Option<Vec<(String, String)>> {
    changed_in(&read(sorting)?)
}

/// The changed parameters of `record` (a record's text): (name, value).
pub fn changed_in(record: &str) -> Option<Vec<(String, String)>> {
    let v = parse(record)?;
    Some(
        v["changed"]
            .as_object()?
            .iter()
            .map(|(k, v)| (k.clone(), v.as_str().map_or_else(|| v.to_string(), str::to_string)))
            .collect(),
    )
}

/// How the records of runs `a` and `b` differ: (what, a's, b's) for the sorter, part, probe,
/// input, device and every parameter whose value differs (none: either has no record).
pub fn differences(a: &Path, b: &Path) -> Option<Vec<(String, String, String)>> {
    let read = |p: &Path| parse(&read(p)?);
    let (a, b) = (read(a)?, read(b)?);
    let text = |v: &Value| match v {
        Value::Null => "—".to_string(),
        Value::String(s) => s.clone(),
        v => v.to_string(),
    };
    let mut out = Vec::new();
    for (what, path) in [
        ("sorter", "/sorter"),
        ("start (s)", "/part/start_sec"),
        ("end (s)", "/part/end_sec"),
        ("probe", "/probe"),
        ("input", "/input"),
        ("device", "/device"),
    ] {
        let (x, y) = (text(a.pointer(path).unwrap_or(&Value::Null)), text(b.pointer(path).unwrap_or(&Value::Null)));
        if x != y {
            out.push((what.to_string(), x, y));
        }
    }
    let params = |v: &Value| -> std::collections::BTreeMap<String, String> {
        v["parameters"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|p| Some((p["name"].as_str()?.to_string(), text(&p["value"]))))
            .collect()
    };
    let (pa, pb) = (params(&a), params(&b));
    let names: std::collections::BTreeSet<&String> = pa.keys().chain(pb.keys()).collect();
    for n in names {
        let (x, y) =
            (pa.get(n).cloned().unwrap_or_else(|| "—".into()), pb.get(n).cloned().unwrap_or_else(|| "—".into()));
        if x != y {
            out.push((n.clone(), x, y));
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_record_is_made_from_its_request() {
        let described = serde_json::json!({"interface": 1, "version": "0.0.17", "sorters": [{"name": "kilosort4",
            "parameters": [{"name": "th_learned", "flag": "--th-learned", "default": 9},
                           {"name": "nt", "flag": "--nt", "default": 61}]}]});
        let described = crate::sorting::describe::parse_describe(PathBuf::from("/p/sorter"), &described).unwrap();
        let request = SortRequest {
            sorter: "kilosort4".into(),
            recording: "/d/rec.bin".into(),
            source: None,
            input: SortInput::Processed("/d/results/rec.v1.processed.zarr".into()),
            start_sec: Some(10.0),
            duration_sec: Some(60.0),
            probe: None,
            parameters: vec![Parameter::new("--th-learned", "8")],
            output: "/d/results/out.sorting.zarr".into(),
        };
        let v = RunRecord::of(&request, &described, 0, "CPU".into()).to_json();
        assert_eq!(v["recording"]["path"], "/d/rec.bin", "the recording, not its processed copy");
        assert_eq!((&v["input"], &v["probe"]), (&json!("processed"), &json!("From the recording")));
        assert_eq!(v["part"], json!({"start_sec": 10.0, "end_sec": 70.0}));
        assert_eq!(v["changed"], json!({"th_learned": "8"}));
        assert_eq!(v["parameters"][1], json!({"name": "nt", "value": "61", "default": "61", "changed": false}));
    }

    #[test]
    fn a_record_keeps_every_parameter_and_the_changed_ones() {
        let r = RunRecord {
            started_unix: 1_796_739_420,
            sorter: "kilosort4".into(),
            programs_version: "0.0.16".into(),
            programs: vec![PathBuf::from("/p/dspk-sort-kilosort")],
            program: None,
            program_sha256: None,
            recording: PathBuf::from("/d/rec.bin"),
            recording_id: None,
            source: None,
            start_sec: None,
            duration_sec: Some(60.0),
            probe: "From the recording".into(),
            raw_input: true,
            processed: None,
            device: "GPU · CUDA".into(),
            params: vec![
                ParamValue { name: "th_learned".into(), value: "8".into(), default: "9".into(), changed: true },
                ParamValue { name: "nt".into(), value: "61".into(), default: "61".into(), changed: false },
            ],
        };
        let v = r.to_json();
        assert_eq!(v["id"], "2026-12-08T14:17:00Z");
        assert_eq!(v["part"]["end_sec"], 60.0);
        assert_eq!(v["parameters"].as_array().unwrap().len(), 2);
        let dir = std::env::temp_dir().join(format!("dspk_run_record_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        r.write(&dir).unwrap();
        assert_eq!(changed(&dir).unwrap(), [("th_learned".to_string(), "8".to_string())]);
        // Another run with th_learned at 7 and a longer part: two differences
        let other = dir.join("b");
        std::fs::create_dir_all(&other).unwrap();
        let mut r2 = r;
        r2.params[0].value = "7".into();
        r2.duration_sec = Some(120.0);
        r2.write(&other).unwrap();
        let d = differences(&dir, &other).unwrap();
        assert_eq!(
            d,
            [
                ("end (s)".to_string(), "60.0".into(), "120.0".into()),
                ("th_learned".to_string(), "8".into(), "7".into())
            ]
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_record_of_0_0_17_is_read_and_a_newer_one_is_left_alone() {
        let old = include_str!("../../tests/data/v0.0.17/dspk-run.json");
        let dir = std::env::temp_dir().join(format!("dspk_run_forms_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join(FILE), old).unwrap();
        assert_eq!(recording(&dir), Some(PathBuf::from("/data/rec.bin")));
        assert_eq!((source(&dir).as_deref(), sorter(&dir).as_deref()), (Some("main"), Some("kilosort4")));
        assert_eq!(changed(&dir).unwrap(), [("th_learned".to_string(), "8".to_string())]);
        assert_eq!(parse(old).unwrap(), serde_json::from_str::<Value>(old).unwrap(), "nothing to change");

        let newer = old.replacen("\"dspk_run\": 1", "\"dspk_run\": 2", 1);
        std::fs::write(dir.join(FILE), &newer).unwrap();
        assert_eq!((recording(&dir), changed(&dir)), (None, None));
        let request = SortRequest {
            sorter: "kilosort4".into(),
            recording: "/data/rec.bin".into(),
            source: None,
            input: SortInput::Raw,
            start_sec: None,
            duration_sec: None,
            probe: None,
            parameters: Vec::new(),
            output: dir.clone(),
        };
        let described = serde_json::json!({"interface": 1, "version": "0.0.18", "sorters": []});
        let described = crate::sorting::describe::parse_describe(PathBuf::from("/p/sorter"), &described).unwrap();
        assert!(RunRecord::of(&request, &described, 0, "CPU".into()).write(&dir).is_err());
        assert_eq!(std::fs::read_to_string(dir.join(FILE)).unwrap(), newer);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
