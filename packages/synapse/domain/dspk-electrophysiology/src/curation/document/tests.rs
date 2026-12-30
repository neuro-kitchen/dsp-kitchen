use super::super::testing::{Folder, agent, ana, edits, times, write_sorting};
use super::*;

fn open(folder: &Folder) -> (Curations, Box<dyn Document>) {
    let curations = Curations::default();
    let document = curations.kind().open(&folder.0).unwrap();
    (curations, document)
}

fn body(document: &dyn Document) -> CurationBody {
    serde_json::from_value(document.body().unwrap()).unwrap()
}

/// The ids of the units there are.
fn units(curations: &Curations, folder: &Folder) -> Vec<usize> {
    let sorting = curations.get(&folder.0).unwrap().now().sorting();
    sorting.alive().map(|u| sorting.units[u].info.unit_id).collect()
}

fn refused(document: &mut dyn Document, json: &str) -> String {
    match document.apply(&agent(), &edits(json)) {
        Err(RuntimeError::Invalid(why)) => why,
        other => panic!("not refused as invalid: {other:?}"),
    }
}

const MERGE: &str = r#"{"op": "merge", "units": [0, 1]}"#;

/// The ids are the document's, and the edits of one apply see the ones before them.
#[test]
fn edits_make_units_and_the_answer_names_them() {
    let folder = Folder::new("edits");
    let (curations, mut document) = open(&folder);
    let made = document
        .apply(
            &agent(),
            &edits(
                r#"[{"op": "merge", "units": [0, 1]}, {"op": "label", "units": [3], "label": "good"},
                    {"op": "split", "unit": 3, "spikes": [1000, 1400]}, {"op": "unmerge", "unit": 3}]"#,
            ),
        )
        .unwrap();
    assert_eq!(made, [json!({"unit": 3}), Value::Null, json!({"unit": 4}), json!({"units": [0, 1]})]);
    assert_eq!(units(&curations, &folder), [0, 1, 2, 4]);

    let now = body(&*document);
    assert_eq!((now.units, now.spikes, now.next_id, now.undone), (4, 19, 5, 0));
    assert_eq!(now.labels.values().sum::<usize>(), 4);
    assert_eq!(now.labels.get("unsorted"), Some(&1), "the split unit: {:?}", now.labels);
    assert_eq!(now.edits[2].edit, Made::Split { unit: 3, spikes: 2, into: 4 }, "how many, not which");
    assert!(now.edits.iter().all(|e| e.group == 1 && e.by.as_deref() == Some("Ben")));
    assert!(now.edits.iter().all(|e| e.via.as_deref() == Some("agent") && e.at.is_some()));
}

#[test]
fn a_refused_edit_leaves_nothing_of_the_others() {
    let folder = Folder::new("atomic");
    let (curations, mut document) = open(&folder);
    let before = document.body().unwrap();
    let why = refused(&mut *document, &format!(r#"[{MERGE}, {{"op": "label", "units": [1], "label": "good"}}]"#));
    assert!(why.starts_with("edit 2 of 2: unit 1 was merged away, into unit 3"), "{why}");
    assert_eq!(document.body().unwrap(), before);
    assert_eq!((document.history(), document.unsaved()), ((false, false), false));
    assert_eq!((units(&curations, &folder), curations.get(&folder.0).unwrap().now().change()), (vec![0, 1, 2], 0));
    // No edits: nothing to undo either
    assert_eq!(document.apply(&ana(), &[]).unwrap(), Vec::<Value>::new());
    assert_eq!(document.history(), (false, false));
}

#[test]
fn a_refusal_says_what_is_wrong() {
    let folder = Folder::new("refusals");
    let (_curations, mut document) = open(&folder);
    for (edit, says) in [
        (r#"{"op": "label", "units": [9], "label": "good"}"#, "no unit 9"),
        (r#"{"op": "label", "units": [], "label": "good"}"#, "at least one unit"),
        (r#"{"op": "label", "units": [0], "label": " "}"#, "empty"),
        (r#"{"op": "merge", "units": []}"#, "at least two"),
        (r#"{"op": "merge", "units": [1]}"#, "at least two"),
        (r#"{"op": "merge", "units": [1, 1]}"#, "twice"),
        (r#"{"op": "merge", "units": [0, 1], "into": 7}"#, "the document chooses"),
        (r#"{"op": "split", "unit": 0, "spikes": []}"#, "no spikes"),
        // A spike of unit 1, and a time nobody fired at
        (r#"{"op": "split", "unit": 0, "spikes": [1000, 1400]}"#, "no spike at sample 1400"),
        (r#"{"op": "split", "unit": 0, "spikes": [1001]}"#, "no spike at sample 1001"),
        (r#"{"op": "unmerge", "unit": 0}"#, "not a merge"),
        (r#"{"op": "melt", "unit": 0}"#, "unknown variant"),
        (r#"{"op": "merge", "units": [0, 1], "unit": 2}"#, "unknown field"),
    ] {
        let why = refused(&mut *document, edit);
        assert!(why.contains(says), "{edit}: {why}");
    }
    let all = json!({"op": "split", "unit": 0, "spikes": times(0)}).to_string();
    assert!(refused(&mut *document, &all).contains("all the spikes"));
}

/// Two callers on one document: each edit is checked against what the other left, an undo takes
/// back a whole apply whoever made it.
#[test]
fn two_callers_edit_and_undo_each_others_groups() {
    let folder = Folder::new("two");
    let (curations, mut document) = open(&folder);
    document.apply(&ana(), &edits(r#"{"op": "label", "units": [2], "label": "noise"}"#)).unwrap();
    document
        .apply(&agent(), &edits(&format!(r#"[{MERGE}, {{"op": "label", "units": [3], "label": "good"}}]"#)))
        .unwrap();
    // Ana still sees units 0 and 1: her edit is refused, her next one is not
    let late = document.apply(&ana(), &edits(MERGE)).unwrap_err();
    assert!(late.to_string().contains("into unit 3"), "{late}");
    document.apply(&ana(), &edits(r#"{"op": "merge", "units": [3, 2]}"#)).unwrap();
    let who = |e: &MadeEdit| format!("{} {}", e.by.as_deref().unwrap_or("nobody"), e.group);
    assert_eq!(body(&*document).edits.iter().map(who).collect::<Vec<_>>(), ["Ana 1", "Ben 2", "Ben 2", "Ana 3"]);
    assert_eq!(units(&curations, &folder), [4]);

    assert!(document.undo());
    assert_eq!(units(&curations, &folder), [2, 3]);
    assert!(document.undo(), "Ana undoes both edits of Ben's");
    assert_eq!(units(&curations, &folder), [0, 1, 2]);
    let now = body(&*document);
    assert_eq!((now.edits.len(), now.undone, document.history()), (1, 3, (true, true)));

    assert!(document.redo());
    assert_eq!(units(&curations, &folder), [2, 3]);
    let now = body(&*document);
    assert_eq!((now.edits[2].group, now.edits[2].by.as_deref()), (2, Some("Ben")));
    assert!(document.redo() && !document.redo());
    assert!(document.undo() && document.undo() && document.undo() && !document.undo());
    assert!(!document.unsaved(), "back to the file");
}

/// An id that was given and taken back is not given again: who saw unit 3 does not find other
/// spikes in it.
#[test]
fn an_undone_units_id_is_not_given_again() {
    let folder = Folder::new("ids");
    let (_curations, mut document) = open(&folder);
    let merge = |document: &mut dyn Document, json: &str| document.apply(&ana(), &edits(json)).unwrap();
    assert_eq!(merge(&mut *document, MERGE), [json!({"unit": 3})]);
    assert!(document.undo() && document.history().1, "a redo exists");
    assert_eq!(body(&*document).next_id, 4);
    assert_eq!(merge(&mut *document, r#"{"op": "merge", "units": [1, 2]}"#), [json!({"unit": 4})]);
    assert!(!document.redo(), "a new edit ends the redo");
    // Undone, saved and opened again: the id is still in the file's redo
    document.undo();
    document.save().unwrap();
    drop(document);
    let (_curations, mut document) = open(&folder);
    assert!(document.history().1);
    assert_eq!(merge(&mut *document, MERGE), [json!({"unit": 5})]);
}

#[test]
fn a_reopened_curation_is_what_was_saved() {
    let folder = Folder::new("reopened");
    let (curations, mut document) = open(&folder);
    let two = format!(r#"[{MERGE}, {{"op": "split", "unit": 3, "spikes": [2000, 2400]}}]"#);
    document.apply(&agent(), &edits(&two)).unwrap();
    document.apply(&ana(), &edits(r#"{"op": "label", "units": [2], "label": "noise"}"#)).unwrap();
    document.undo();
    assert!(document.unsaved());
    document.save().unwrap();
    assert!(!document.unsaved());
    let (saved, sorting) = (body(&*document), curations.get(&folder.0).unwrap().now().sorting());
    drop(document);
    assert!(curations.get(&folder.0).is_none(), "closed");

    let (curations, mut document) = open(&folder);
    let again = body(&*document);
    // The file keeps no groups: one each
    assert_eq!(again.edits.iter().map(|e| e.group).collect::<Vec<_>>(), [1, 2]);
    let ungrouped = |mut b: CurationBody| {
        b.edits.iter_mut().for_each(|e| e.group = 0);
        b
    };
    assert_eq!(ungrouped(again), ungrouped(saved));
    assert_eq!(curations.get(&folder.0).unwrap().now().sorting().unit_of, sorting.unit_of);
    assert_eq!((document.history(), document.unsaved()), ((true, true), false));
    assert!(document.redo(), "the undone edit is kept");
    assert_eq!(body(&*document).labels.get("noise"), Some(&1));
    assert!(document.undo() && document.undo());
    assert_eq!(units(&curations, &folder), [2, 3], "one edit at a time: the merge stays");
}

/// The file is the one the desktop app and Python read, and theirs opens here.
#[test]
fn the_file_is_the_logs_own() {
    let folder = Folder::new("file");
    let (_curations, mut document) = open(&folder);
    document.apply(&agent(), &edits(MERGE)).unwrap();
    document.apply(&agent(), &edits(r#"{"op": "split", "unit": 3, "spikes": [1000]}"#)).unwrap();
    document.save().unwrap();
    let text = std::fs::read_to_string(folder.0.join(CURATION_FILE)).unwrap();
    let mut log = Curation::load(&folder.0).unwrap();
    assert_eq!(
        log.ops,
        [CurationOp::Merge { units: vec![0, 1], into: 3 }, CurationOp::Split { unit: 3, spikes: vec![1000], into: 4 }]
    );
    assert_eq!((log.meta[1].by.as_deref(), log.meta[1].via.as_deref()), (Some("Ben"), Some("agent")));
    assert!(!folder.0.join(format!("{CURATION_FILE}.tmp")).exists());
    // Byte for byte what the log writes, but for the time of the save
    let mut file = log.file();
    file.saved_at = serde_json::from_str::<Value>(&text).unwrap()["saved_at"].as_str().map(str::to_string);
    assert_eq!(text, serde_json::to_string_pretty(&file).unwrap());

    drop(document);
    log.push(CurationOp::Label { units: vec![4], label: "good".into() });
    log.save(&folder.0).unwrap();
    let (_curations, document) = open(&folder);
    assert_eq!(body(&*document).labels.get("good"), Some(&2), "unit 4, and unit 2 as the sorter labelled it");
}

/// Something else saved meanwhile: the save is refused, neither side's edits are lost.
#[test]
fn a_file_changed_by_something_else_is_not_written_over() {
    let folder = Folder::new("conflict");
    let path = folder.0.join(CURATION_FILE);
    let (_curations, mut document) = open(&folder);
    document.apply(&ana(), &edits(MERGE)).unwrap();
    let mut other = Curation::default();
    other.push(CurationOp::Label { units: vec![0], label: "good".into() });
    other.save(&folder.0).unwrap();
    let theirs = std::fs::read(&path).unwrap();

    let refused = document.save().unwrap_err();
    assert!(matches!(&refused, RuntimeError::Conflict(why) if why.contains(CURATION_FILE)), "{refused:?}");
    assert_eq!(std::fs::read(&path).unwrap(), theirs);
    assert!(!folder.0.join(format!("{CURATION_FILE}.tmp")).exists());
    assert!(document.unsaved() && body(&*document).edits.len() == 1, "the edits are still here");

    // As the refusal says: their file moved away, the save goes through; then only ours writes it
    std::fs::rename(&path, folder.0.join("theirs.json")).unwrap();
    document.save().unwrap();
    // The same bytes written again are no change
    std::fs::write(&path, std::fs::read(&path).unwrap()).unwrap();
    document.apply(&ana(), &edits(r#"{"op": "label", "units": [3], "label": "good"}"#)).unwrap();
    document.save().unwrap();
    assert_eq!(Curation::load(&folder.0).unwrap().ops.len(), 2);
}

#[test]
fn a_curation_is_not_saved_into_another_sorting() {
    let folder = Folder::new("resorted");
    let (_curations, mut document) = open(&folder);
    document.apply(&ana(), &edits(MERGE)).unwrap();
    std::fs::remove_dir_all(&folder.0).unwrap();
    write_sorting(&folder.0, 1);
    assert!(matches!(document.save(), Err(RuntimeError::Conflict(_))));
    assert!(!folder.0.join(CURATION_FILE).exists() && document.unsaved());
}

#[test]
fn a_discard_goes_back_to_the_file() {
    let folder = Folder::new("discard");
    let (curations, mut document) = open(&folder);
    document.apply(&ana(), &edits(r#"{"op": "label", "units": [2], "label": "noise"}"#)).unwrap();
    document.save().unwrap();
    document.apply(&agent(), &edits(MERGE)).unwrap();
    document.discard().unwrap();
    assert!(!document.unsaved() && body(&*document).edits.len() == 1, "the edit that was saved stays");
    assert_eq!(units(&curations, &folder), [0, 1, 2]);
    assert_eq!(document.apply(&ana(), &edits(MERGE)).unwrap(), [json!({"unit": 4})], "3 was given already");

    // The way out of a refused save: their file is what one goes on from
    let mut other = Curation::default();
    other.push(CurationOp::Label { units: vec![0], label: "mua".into() });
    other.save(&folder.0).unwrap();
    assert!(document.save().is_err());
    document.discard().unwrap();
    assert_eq!(body(&*document).labels.get("mua"), Some(&1));
    document.apply(&ana(), &edits(MERGE)).unwrap();
    document.save().unwrap();
    assert_eq!(Curation::load(&folder.0).unwrap().ops.len(), 2);

    // Another sorting in its place: its units are not these
    std::fs::remove_dir_all(&folder.0).unwrap();
    write_sorting(&folder.0, 1);
    document.apply(&ana(), &edits(r#"{"op": "label", "units": [2], "label": "good"}"#)).unwrap();
    assert!(matches!(document.save(), Err(RuntimeError::Conflict(_))));
    document.discard().unwrap();
    assert!(!document.unsaved() && body(&*document).edits.is_empty());
    assert_eq!(units(&curations, &folder), [0, 1, 2, 3], "the sorting that is there now");
    assert_eq!(curations.paths().len(), 1);
}

/// The sorters' own labels are read as curation's, and an edit that uses one is kept as curation's.
#[test]
fn the_sorters_labels_are_curations() {
    let folder = Folder::new("labels");
    let (_curations, mut document) = open(&folder);
    assert_eq!(body(&*document).labels.keys().collect::<Vec<_>>(), ["good"], "stored as SingleUnit");
    document.apply(&ana(), &edits(r#"{"op": "label", "units": [1], "label": "MultiUnit"}"#)).unwrap();
    assert_eq!(body(&*document).labels.get("mua"), Some(&1));
}

/// A page that runs alone: the sorting is in its memory, and so is what it saved.
#[test]
fn a_sorting_in_memory_is_curated_without_a_disk() {
    let base = Arc::new(dspk_synapse::curation::sorting::testing::sorting_of_units(&[(0, 0, 3), (1, 0, 2)]));
    let (curations, path) = (Curations::default(), Path::new("picked.sorting.zarr"));
    curations.hand(path, base, Curation::default());
    let mut document = curations.kind().open(path).unwrap();
    document.apply(&ana(), &edits(MERGE)).unwrap();
    document.save().unwrap();
    assert!(!document.unsaved() && !path.exists());
    document.apply(&ana(), &edits(r#"{"op": "label", "units": [2], "label": "good"}"#)).unwrap();
    document.discard().unwrap();
    assert_eq!(curations.get(path).unwrap().now().log().file().ops.len(), 1, "back to what was saved");
    drop(document);
    assert_eq!(body(&*curations.kind().open(path).unwrap()).edits.len(), 1, "and opened again as saved");
}

#[test]
fn what_is_not_a_sorting_does_not_open() {
    let folder = Folder::new("missing");
    let kind = Curations::default().kind();
    let missing = kind.open(&folder.0.join("nothing.sorting.zarr")).err().unwrap();
    assert!(matches!(missing, RuntimeError::NotFound(_)), "{missing:?}");
    std::fs::write(folder.0.join(CURATION_FILE), "not json").unwrap();
    assert!(kind.open(&folder.0).is_err(), "a file it cannot read is not taken for an empty curation");
}

#[test]
fn the_kind_is_described_with_schemas() {
    let kind = Curations::default().kind().describe();
    assert_eq!(kind.kind, "curation");
    let edit = kind.edit.to_string();
    assert!(["label", "merge", "split", "unmerge"].iter().all(|op| edit.contains(&format!("\"{op}\""))), "{edit}");
    assert!(!edit.contains("\"into\""), "the caller does not choose ids: {edit}");
    assert!(kind.body["properties"]["next_id"].is_object(), "{}", kind.body);
}
