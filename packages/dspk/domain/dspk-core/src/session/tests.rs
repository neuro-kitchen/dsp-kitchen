//! A session as its clients have it: edits, what is refused, undo, the file, and its epochs beside
//! the recording.

use dspk_session::derived::epochs::{Home, load};
use kitchen_client::{Change, DocState, Reach, Runtime as _, RuntimeError, Watched};
use serde_json::{Value, json};

use super::KIND;
use crate::Core;
use crate::tests::{Folder, ana};

struct Work {
    folder: Folder,
    core: Core,
    doc: String,
}

impl Work {
    fn new(name: &str) -> Self {
        let folder = Folder::new(name);
        let core = Core::new(&folder.0, Vec::new()).unwrap();
        let doc = core.local().open_doc(&ana(), KIND, "day").unwrap().info.doc;
        Self { folder, core, doc }
    }

    /// As a client's.
    fn edit(&self, edits: Value) -> Result<Vec<Value>, RuntimeError> {
        let edits = if let Value::Array(edits) = edits { edits } else { vec![edits] };
        self.core.documents().apply_by(&ana(), Reach::Clients, &self.doc, edits, None).map(|(_, made)| made)
    }

    fn refused(&self, edits: Value) -> String {
        self.edit(edits).unwrap_err().to_string()
    }

    fn now(&self) -> DocState {
        self.core.local().get_doc(&ana(), &self.doc).unwrap()
    }

    fn opened(name: &str) -> Self {
        let work = Self::new(name);
        let made = work.edit(json!({ "command": "open_view", "recording": { "path": "day/rec.bin" } })).unwrap();
        assert_eq!(made, [json!({ "view": "v1", "source": "s1" })]);
        work
    }
}

fn step(op: &str, params: Value) -> Value {
    json!({ "command": "add_step", "view": "v1", "op": op, "params": params })
}

#[test]
fn a_session_is_edited_undone_and_saved_as_the_app_has_it() {
    let work = Work::opened("session");
    let open = work.core.sessions().get(&work.folder.0.join("day")).unwrap();
    let change = open.change();
    let both = json!([step("iir", json!({ "low_hz": 50, "high_hz": 200 })), step("car", json!({}))]);
    assert_eq!(work.edit(both).unwrap(), [json!({ "step": "iir" }), json!({ "step": "car" })]);
    assert_eq!((open.doc().views[0].ops.len(), open.change()), (2, change + 1), "drawn with no JSON");
    assert_eq!(open.doc().views[0].recording.path, work.folder.0.join("day/rec.bin"), "whole, as the app keeps it");

    // One undo takes back what was applied together
    let undone = work.core.local().undo_doc(&ana(), &work.doc).unwrap();
    assert_eq!(undone.body["views"][0]["ops"], json!([]));
    work.core.local().redo_doc(&ana(), &work.doc).unwrap();
    let off = json!({ "command": "enable_op", "view": "v1", "op": "car", "enabled": false });
    work.edit(json!([off, { "command": "move_op", "view": "v1", "op": "car", "index": 0 }])).unwrap();

    let saved = work.core.local().save_doc(&ana(), &work.doc).unwrap();
    assert!(!saved.info.unsaved);
    let file = work.folder.0.join("day/.dspk/session.json");
    let read = dspk_session::session::SessionDoc::load(&file).unwrap();
    assert_eq!(read, *open.doc());
    assert_eq!(
        read.views[0].ops.iter().map(|o| (o.id.as_str(), o.enabled)).collect::<Vec<_>>(),
        [("car", false), ("iir", true)]
    );
    let project = std::fs::read_to_string(work.folder.0.join("day/project.dspk.json")).unwrap();
    assert!(project.contains("rec.bin"), "{project}");
}

#[test]
fn an_edit_that_cannot_be_is_refused_with_what_can() {
    let work = Work::opened("refused");
    let before = work.now().body;
    let why = work.refused(step("reverb", json!({})));
    assert!(why.contains("no operation \"reverb\"") && why.contains("iir"), "{why}");
    let why = work.refused(step("iir", json!({ "low_hz": -5, "high_hz": 200 })));
    assert!(why.contains("low_hz is at least"), "{why}");
    // The recording is at 1000 Hz
    let why = work.refused(step("iir", json!({ "low_hz": 50, "high_hz": 600 })));
    assert!(why.contains("high_hz is below 500 Hz"), "{why}");
    // Together or not at all
    let why = work.refused(json!([step("car", json!({})), step("reverb", json!({}))]));
    assert!(why.starts_with("edit 2 of 2: ") && why.ends_with("(none of them was applied)"), "{why}");
    let channel = json!({ "command": "open_view", "recording": { "path": "day/rec.bin", "channels": [0, 2] } });
    assert!(work.refused(channel).contains("no channel 2"));
    assert!(work.refused(json!({ "command": "blur" })).starts_with("not an edit of a session"));
    assert_eq!(work.now().body, before);
}

#[test]
fn a_client_names_only_what_the_folder_holds() {
    let work = Work::opened("kept_to");
    std::fs::write(work.folder.0.join("run.py"), "print('hi')").unwrap();
    let open = |path: &str| json!({ "command": "open_view", "recording": { "path": path } });
    for path in ["/etc/hosts", "../rec.bin", ".hidden/b.note", "dspk://lab/rec.bin"] {
        let refused = work.edit(open(path));
        assert!(matches!(refused, Err(RuntimeError::Forbidden(_))), "{path}: {refused:?}");
    }
    assert!(work.edit(open("day/none.bin")).is_err(), "nothing there");
    // A script is run: only those offered, not any file that is there
    let script = json!({ "command": "add_op", "view": "v1", "node": { "op": "script", "path": "run.py" } });
    assert!(work.refused(script).contains("not a script offered here"));
    let link =
        |path: &str| json!({ "command": "set_plugin_data", "view": "v1", "plugin": "notes", "data": { "note": path } });
    assert!(matches!(work.edit(link("/etc/hosts")), Err(RuntimeError::Forbidden(_))));
    work.edit(link("a.note")).unwrap();
    let kept = &work.now().body["views"][0]["plugins"]["notes"]["note"];
    assert_eq!(*kept, json!(work.folder.0.join("a.note")));
    for path in ["day/rec.bin", "nowhere"] {
        assert!(work.core.local().open_doc(&ana(), KIND, path).is_err(), "{path} is no project");
    }
}

#[test]
fn a_session_changed_by_something_else_is_not_written_over() {
    let work = Work::opened("conflict");
    let (runtime, file) = (work.core.local(), work.folder.0.join("day/.dspk/session.json"));
    runtime.save_doc(&ana(), &work.doc).unwrap();
    let mut other = dspk_session::session::SessionDoc::load(&file).unwrap();
    other.keep_original.push("rec.bin".into());
    other.save(&file).unwrap();
    work.edit(step("car", json!({}))).unwrap();
    let refused = runtime.save_doc(&ana(), &work.doc);
    assert!(matches!(refused, Err(RuntimeError::Conflict(_))), "{refused:?}");
    assert!(work.now().info.unsaved, "the edits are still here");
    let back = runtime.discard_doc(&ana(), &work.doc).unwrap();
    assert_eq!((&back.body["keep_original"], &back.body["views"][0]["ops"]), (&json!(["rec.bin"]), &json!([])));
    assert_eq!((back.info.unsaved, back.info.can_undo), (false, false));
}

#[test]
fn epochs_are_kept_beside_their_recording_and_come_with_it() {
    let work = Work::opened("epochs");
    let recording = work.folder.0.join("day/rec.bin");
    let span = json!({ "recording": "day/rec.bin", "kind": "stimulus", "start_sec": 0.25, "end_sec": 0.5 });
    let made = work.edit(json!({ "command": "set_epoch", "epoch": span })).unwrap();
    assert_eq!(made, [json!({ "epoch": "e1" })]);
    assert!(load(&recording, Home::Derived).unwrap().is_empty(), "nothing is written before a save");
    work.core.local().save_doc(&ana(), &work.doc).unwrap();
    assert_eq!(load(&recording, Home::Derived).unwrap()[0].name, "stimulus 1");

    // The session of the folder above knows nothing yet: the recording brings its epochs
    let doc = work.core.local().open_doc(&ana(), KIND, ".").unwrap().info.doc;
    let open = json!({ "command": "open_view", "recording": { "path": "day/rec.bin" } });
    let runtime = work.core.local();
    runtime.apply_edits(&ana(), &doc, vec![open], None).unwrap();
    assert_eq!(runtime.get_doc(&ana(), &doc).unwrap().body["epochs"][0]["start_sec"], 0.25);
    // Taken back and saved, they are still beside the recording
    runtime.undo_doc(&ana(), &doc).unwrap();
    runtime.save_doc(&ana(), &doc).unwrap();
    assert_eq!(load(&recording, Home::Derived).unwrap().len(), 1);
}

#[test]
fn whoever_watches_a_session_is_told_of_its_edits() {
    let work = Work::opened("watched");
    let watched = Watched { docs: vec![work.doc.clone()], ..Default::default() };
    let events = work.core.local().subscribe(&ana(), watched).unwrap();
    events.recv().unwrap();
    work.edit(step("car", json!({}))).unwrap();
    let told = events.recv().unwrap();
    let Change::Doc { by, made, .. } = told.change else { panic!("{told:?}") };
    assert_eq!((by.by.as_str(), made), ("ana", vec![json!({ "step": "car" })]));
}
