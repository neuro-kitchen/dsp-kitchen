//! A core over a small folder: its recordings, and a plug that has a call and a file of its own.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use dspk::io::write_raw;
use dspk_ops::base::{MemoryOrder, MemoryRecording, SampleFormat};
use kitchen_client::{Answer, Caller, Method, Reach, Reply, Request, Runtime as _, RuntimeError};
use kitchen_contract::{Format, Type};
use serde_json::{Value, json};

use super::{Asked, Core, Plug};

/// Has `notes.where`, which says where a path is, and the files `*.note`.
struct Notes;

impl Plug for Notes {
    fn methods(&self) -> Vec<Method> {
        let any = json!({});
        let summary = "Where a file is".to_string();
        let (changes, starts_run) = (false, false);
        vec![Method { name: "notes.where".into(), summary, changes, starts_run, takes: any.clone(), gives: any }]
    }

    fn call(&self, asked: &Asked, _: &str, body: Value) -> Reply<Value> {
        let path = asked.path(Path::new(body.as_str().unwrap_or_default()))?;
        Ok(json!({ "path": path, "client": asked.reach == Reach::Clients, "by": asked.caller.by }))
    }

    fn types(&self) -> Vec<Type> {
        vec![Type::new("dspk:note")]
    }

    fn source(&self, path: &Path) -> Option<(Type, Format)> {
        path.extension().is_some_and(|e| e == "note").then(|| (Type::new("dspk:note"), Format("text".into())))
    }

    fn describe(&self, path: &Path) -> Reply<Value> {
        Ok(json!({ "words": std::fs::read_to_string(path).unwrap_or_default() }))
    }
}

pub(crate) struct Folder(pub(crate) PathBuf);

impl Folder {
    /// `day/rec.bin` (2 channels of 1000 samples: 0, 1, 2, … and its negative) and `a.note`.
    pub(crate) fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("dspk_core_{name}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("day")).unwrap();
        let data = (0..2000).map(|i| if i < 1000 { i as f32 } else { 1000.0 - i as f32 }).collect();
        let recording = MemoryRecording::new("rec", data, 2, 1000.0).unwrap();
        let path = dir.join("day/rec.bin");
        write_raw(&recording, &path, SampleFormat::F32, MemoryOrder::ChannelMajor, 1.0, 1000, |_, _| {}).unwrap();
        std::fs::write(dir.join("a.note"), "hello").unwrap();
        std::fs::create_dir_all(dir.join(".hidden")).unwrap();
        std::fs::write(dir.join(".hidden/b.note"), "no").unwrap();
        Self(dir.canonicalize().unwrap())
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

pub(crate) fn ana() -> Caller {
    Caller::new("ana", "test")
}

#[test]
fn a_core_tells_what_its_folder_holds() {
    let folder = Folder::new("sources");
    let core = Core::new(&folder.0, vec![Arc::new(Notes)]).unwrap();
    let ask = |request: Request| core.local().call(&ana(), request);
    let Answer::Sources { sources } = ask(Request::Sources).unwrap() else { panic!("not the sources") };
    let found: Vec<_> = sources.iter().map(|s| (s.path.as_str(), s.ty.as_str(), s.format.as_str())).collect();
    assert_eq!(found, [("a.note", "dspk:note", "text"), ("day/rec.bin", "signal", "raw")]);

    let describe = |path: &str| match ask(Request::SourceDescribe { path: path.into() }).unwrap() {
        Answer::Described { description } => description,
        other => panic!("not a description: {other:?}"),
    };
    assert_eq!(describe("a.note"), json!({ "words": "hello" }));
    let recording = describe("day/rec.bin");
    let signal = &recording["signals"][0];
    assert_eq!((&signal["channels"], &signal["samples"]), (&json!(2), &json!(1000)), "{recording}");
    assert_eq!((&signal["seconds"], &recording["default"]), (&json!(1.0), &signal["id"]), "{recording}");

    let range = |start: [u64; 2], size: [u64; 2]| {
        let (start, size) = (start.to_vec(), size.to_vec());
        let path = "day/rec.bin".into();
        ask(Request::SourceRange { path, array: String::new(), start, size, compression: String::new() })
    };
    let Answer::Region { dtype, data, .. } = range([0, 10], [2, 2]).unwrap() else { panic!("not a region") };
    let values: Vec<f32> = data.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
    assert_eq!((dtype.as_str(), values), ("f32", vec![10.0, 11.0, -10.0, -11.0]));
    assert!(range([1, 0], [2, 2]).is_err() && range([0, 999], [1, 2]).is_err());
}

#[test]
fn a_plug_is_asked_by_name_and_told_who_asks() {
    let folder = Folder::new("plug");
    let core = Core::new(&folder.0, vec![Arc::new(Notes)]).unwrap();
    let request = |path: &str| Request::AppCall { method: "notes.where".into(), body: json!(path) };
    let own = core.local().call(&ana(), request("/elsewhere/x")).unwrap();
    assert_eq!(own, Answer::AppAnswer { body: json!({ "path": "/elsewhere/x", "client": false, "by": "ana" }) });
    let client = core.local().call_from_client(&ana(), request("a.note")).unwrap();
    let path = folder.0.join("a.note");
    assert_eq!(client, Answer::AppAnswer { body: json!({ "path": path, "client": true, "by": "ana" }) });
    for path in ["/elsewhere/x", "../x", ".hidden/b.note"] {
        let refused = core.local().call_from_client(&ana(), request(path));
        assert!(matches!(refused, Err(RuntimeError::Forbidden(_))), "{path}: {refused:?}");
    }
    let unknown = Request::AppCall { method: "notes.what".into(), body: Value::Null };
    assert!(matches!(core.local().call(&ana(), unknown), Err(RuntimeError::NotFound(_))));
    assert!(Core::new(&folder.0, vec![Arc::new(Notes), Arc::new(Notes)]).is_err(), "one call, two plugs");
}

#[test]
fn a_recording_is_one_object_until_its_file_changes() {
    let folder = Folder::new("kept");
    let core = Core::new(&folder.0, Vec::new()).unwrap();
    let path = folder.0.join("day/rec.bin");
    let read = || core.recordings().stored(&path, "").unwrap();
    let first = read();
    assert!(Arc::ptr_eq(&first, &read()));
    assert!(Arc::ptr_eq(&first, &core.recordings().processed(&path, "", &[]).unwrap()), "no ops: as stored");
    let more = MemoryRecording::new("rec", vec![0.0; 4000], 2, 1000.0).unwrap();
    write_raw(&more, &path, SampleFormat::F32, MemoryOrder::ChannelMajor, 1.0, 1000, |_, _| {}).unwrap();
    assert_eq!((first.info().samples, read().info().samples), (1000, 2000));
}
