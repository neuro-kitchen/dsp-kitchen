//! A sorting on disk, curated by the app and by somebody else in the same core.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use dspk_app_api::data::core;
use dspk_app_api::data::preferences::Session;
use dspk_app_api::data::store::Store;
use dspk_app_api::navigation::route::Workspace;
use dspk_app_api::plugin::AppPlugin as _;
use dspk_electrophysiology::curation::document::{CurationEdit, KIND};
use dspk_synapse::curation::CURATION_FILE;
use dspk_synapse::io::sorting::save_sorting_zarr;
use dspk_synapse::types::{SortedUnit, SortingOutput, WaveformTemplate};
use gpui_kit::{AppContext as _, Entity, TestAppContext};
use kitchen_client::{Answer, Caller, Request, Runtime as _};
use serde_json::{Value, json};

use super::SynapseState;
use super::desk::{Desk, curations};
use super::replay::again;
use crate::curation::{Curation, CurationOp};
use crate::spikes::{Mode, mode};

/// A project folder of a test, with one sorting: units 0, 1 and 2, labelled as the sorters do.
pub(crate) struct Sorted {
    dir: PathBuf,
    pub(crate) sorting: PathBuf,
}

impl Sorted {
    pub(crate) fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("dspk_app_curation_{name}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let sorting = dir.join(format!("{name}.sorting.zarr"));
        let unit = |id: usize| {
            let times: Vec<u64> = (1..=8 - id as u64).map(|k| k * 1000 + 300 * id as u64).collect();
            let (amplitudes, places) = (vec![60.0; times.len()], vec![[0.0; 3]; times.len()]);
            let mut mean = vec![0.0f32; 20];
            mean[5] = -10.0 - id as f32;
            let template = WaveformTemplate::new(vec![0], 20, mean, vec![0.0; 20]);
            SortedUnit::from_spikes(id, 0, times, amplitudes, places, Some(template), 30_000.0, 30_000, 1.0)
        };
        let units = (0..3).map(unit).collect();
        save_sorting_zarr(&SortingOutput::new("test", 30_000.0, 30_000, None, units, None), &sorting).unwrap();
        Self { dir, sorting }
    }

    /// Another client of the app's core: opens the curation, and makes `edit` in it.
    pub(crate) fn agent(&self, edit: Value) -> Vec<Value> {
        let core = core::of(&core::folder_of(&self.sorting)).unwrap();
        let bo = Caller::new("bo", "mcp");
        let path = self.sorting.to_string_lossy().into_owned();
        let Answer::Doc { state } = core.local().call(&bo, Request::DocOpen { kind: KIND.into(), path }).unwrap()
        else {
            panic!("not opened")
        };
        let doc = state.info.doc;
        let request = Request::DocApply { doc: doc.clone(), edits: vec![edit], if_revision: None };
        let Answer::Applied { made, .. } = core.local().call(&bo, request).unwrap() else { panic!("not applied") };
        core.local().call(&bo, Request::DocClose { doc }).unwrap();
        made
    }
}

impl Drop for Sorted {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// The plugin's state in a test app, with the sorting at `path` opened on its own.
pub(crate) fn opened(cx: &mut TestAppContext, path: &Path) -> (Entity<Store>, Entity<SynapseState>) {
    cx.executor().allow_parking();
    let (store, state) = cx.update(|cx| {
        gpui_kit::init(cx);
        dspk_app_api::data::services::Services::install(cx);
        let store = cx.new(|_| Store::new(Session::new(), None));
        let state = cx.new(|cx| SynapseState::new(store.clone(), cx));
        super::install(state.clone(), cx);
        state.update(cx, |s, cx| s.set_standalone_sorting(path.to_path_buf(), cx));
        (store, state)
    });
    until(cx, &state, |s| s.sorting(path).is_some());
    (store, state)
}

/// Waits until `done`.
pub(crate) fn until(cx: &mut TestAppContext, state: &Entity<SynapseState>, done: impl Fn(&SynapseState) -> bool) {
    for _ in 0..1000 {
        cx.run_until_parked();
        if cx.update(|cx| done(state.read(cx))) {
            return;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    panic!("timed out: {}", cx.update(|cx| state.read(cx).store.read(cx).status.clone()));
}

fn label(state: &SynapseState, path: &Path, unit: usize) -> String {
    let sorting = state.sorting(path).unwrap();
    sorting.units[sorting.by_id[&(unit as i32)]].info.quality_label.clone()
}

/// How often the question at closing names the sorting of the test `together` (the cores are the
/// program's: another test's may have something unsaved).
fn asked(state: &Entity<SynapseState>, cx: &gpui_kit::App) -> usize {
    super::unsaved_curations(&state.downgrade(), cx).iter().filter(|u| u.what.contains("together")).count()
}

#[gpui_kit::test]
fn the_app_and_an_agent_curate_one_document(cx: &mut TestAppContext) {
    let sorted = Sorted::new("together");
    let path = sorted.sorting.as_path();
    let (_, state) = opened(cx, path);
    let before = cx.update(|cx| state.read(cx).sorting(path).unwrap());

    // Two edits at once are made in their order
    let merged: Arc<std::sync::Mutex<Vec<usize>>> = Arc::default();
    cx.update(|cx| {
        state.update(cx, |s, cx| {
            let merged = merged.clone();
            let told = move |_: &mut SynapseState, made: Vec<usize>, _: &mut gpui_kit::Context<SynapseState>| {
                *merged.lock().unwrap() = made;
            };
            s.curate(path, CurationEdit::Merge { units: vec![0, 1] }, told, cx);
            let good = CurationEdit::Label { units: vec![2], label: "good".into() };
            s.curate(path, good, |_, _, _| {}, cx);
        });
    });
    until(cx, &state, |s| s.curation(path).is_some_and(|now| now.edits == 2));
    assert_eq!(*merged.lock().unwrap(), [3], "the new unit");
    cx.update(|cx| {
        let s = state.read(cx);
        assert_eq!(label(s, path, 2), "good");
        assert!(!Arc::ptr_eq(&before, &s.sorting(path).unwrap()));
        let now = s.curation(path).unwrap();
        assert!(now.unsaved && now.can_undo && !now.can_redo);
        assert_eq!(asked(&state, cx), 1, "asked about at closing");
    });

    // Somebody else's edit shows, and the app's undo takes the last one back, whoever made it
    sorted.agent(json!({"op": "label", "units": [3], "label": "noise"}));
    until(cx, &state, |s| s.curation(path).is_some_and(|now| now.edits == 3) && label(s, path, 3) == "noise");
    cx.update(|cx| state.update(cx, |s, cx| s.undo(path, false, cx)));
    until(cx, &state, |s| s.curation(path).is_some_and(|now| now.edits == 2 && now.can_redo));

    cx.update(|cx| state.update(cx, |s, cx| s.save_curation(path, cx)));
    until(cx, &state, |s| s.curation(path).is_some_and(|now| !now.unsaved));
    assert!(path.join(CURATION_FILE).is_file());
    cx.update(|cx| assert_eq!(asked(&state, cx), 0));
}

/// The question at closing saves on the spot: the app closes only when nothing is unsaved.
#[gpui_kit::test]
fn undo_in_curate_is_of_the_curation(cx: &mut TestAppContext) {
    let sorted = Sorted::new("undo-key");
    let path = sorted.sorting.as_path();
    let (store, state) = opened(cx, path);
    let good = CurationEdit::Label { units: vec![0], label: "good".into() };
    cx.update(|cx| state.update(cx, |s, cx| s.curate(path, good, |_, _, _| {}, cx)));
    until(cx, &state, |s| s.curation(path).is_some_and(|now| now.can_undo));

    let plugin = crate::plugin::SynapsePlugin::new();
    let undo = |cx: &mut TestAppContext, workspace, mode, redo| {
        cx.update(|cx| {
            mode::set(mode, cx);
            plugin.undo(workspace, &store, redo, cx)
        })
    };
    assert!(!undo(cx, Workspace::Explore, Mode::Curate, false), "Explore: the project's");
    assert!(!undo(cx, Workspace::Sorting, Mode::Sort, false), "Sort: the project's");
    assert!(undo(cx, Workspace::Sorting, Mode::Curate, false));
    until(cx, &state, |s| s.curation(path).is_some_and(|now| !now.can_undo && now.can_redo));
    // With nothing left to take back the project is not touched either
    assert!(undo(cx, Workspace::Sorting, Mode::Curate, false));
    assert!(undo(cx, Workspace::Sorting, Mode::Curate, true));
    until(cx, &state, |s| s.curation(path).is_some_and(|now| now.can_undo && !now.can_redo));
}

#[gpui_kit::test]
fn a_save_at_closing_is_over_when_it_returns(cx: &mut TestAppContext) {
    let sorted = Sorted::new("closing");
    let path = sorted.sorting.as_path();
    let (_, state) = opened(cx, path);
    cx.update(|cx| {
        state.update(cx, |s, cx| {
            // The second still waits for the first
            for label in ["good", "noise"] {
                let edit = CurationEdit::Label { units: vec![0], label: label.into() };
                s.curate(path, edit, |_, _, _| {}, cx);
            }
        });
    });
    until(cx, &state, |s| s.curation(path).is_some_and(|now| now.unsaved));
    cx.update(|cx| {
        state.update(cx, |s, cx| s.save_now(path, cx));
        assert!(!state.read(cx).curation(path).unwrap().unsaved);
    });
    assert!(path.join(CURATION_FILE).is_file());
}

#[gpui_kit::test]
fn a_refused_save_is_answered_by_discarding_or_by_going_on(cx: &mut TestAppContext) {
    let sorted = Sorted::new("conflict");
    let path = sorted.sorting.as_path();
    let (_, state) = opened(cx, path);
    let ours = || CurationEdit::Label { units: vec![0], label: "mua".into() };
    cx.update(|cx| state.update(cx, |s, cx| s.curate(path, ours(), |_, _, _| {}, cx)));
    until(cx, &state, |s| s.curation(path).is_some_and(|now| now.unsaved));

    // Another program writes the file meanwhile
    let theirs = json!({"dspk_curation": 1, "ops": [{"op": "label", "units": [1], "label": "noise"}]});
    std::fs::write(path.join(CURATION_FILE), theirs.to_string()).unwrap();
    let save = |cx: &mut TestAppContext| {
        cx.update(|cx| state.update(cx, |s, cx| s.save_curation(path, cx)));
        until(cx, &state, |s| s.conflict(path).is_some());
    };
    save(cx);
    assert_eq!(std::fs::read_to_string(path.join(CURATION_FILE)).unwrap(), theirs.to_string(), "not overwritten");

    cx.update(|cx| state.update(cx, |s, cx| s.keep_editing(path, cx)));
    cx.update(|cx| {
        let s = state.read(cx);
        assert!(s.conflict(path).is_none() && s.curation(path).unwrap().unsaved);
    });

    save(cx);
    cx.update(|cx| state.update(cx, |s, cx| s.discard(path, cx)));
    until(cx, &state, |s| s.conflict(path).is_none() && s.curation(path).is_some_and(|now| !now.unsaved));
    until(cx, &state, |s| label(s, path, 1) == "noise");
    cx.update(|cx| assert_ne!(label(state.read(cx), path, 0), "mua"));
}

/// What a page does after its server started again: its unsaved merge gets another id there, and the
/// label it gave the merged unit goes to that one.
#[gpui_kit::test]
async fn unsaved_edits_are_made_again_with_the_ids_units_have_then(cx: &mut TestAppContext) {
    cx.executor().allow_parking();
    let sorted = Sorted::new("again");
    curations();
    let core = core::of(&core::folder_of(&sorted.sorting)).unwrap();
    let desk = Desk::Here(core.local().clone(), cx.executor());
    let me = Caller::new("ana", "page");
    let (info, _events) = desk.open(&me, sorted.sorting.to_string_lossy().into_owned()).await.unwrap();
    let mut was = Curation::default();
    was.push(CurationOp::Merge { units: vec![0, 1], into: 9 });
    was.push(CurationOp::Label { units: vec![9], label: "good".into() });

    let (info, left) = again(&desk, &me, info, &Curation::default(), (&was, true)).await;
    assert_eq!(left, None);
    let read = json!({ "doc": info.doc, "unit": 3 });
    let unit = desk.method(&me, "curation.unit", read).await.unwrap();
    assert_eq!(unit["row"]["label"], "good", "{unit}");

    // One that is refused stops there, and says how far it came
    let mut now = was.clone();
    now.saved = now.ops.len();
    was.push(CurationOp::Label { units: vec![77], label: "mua".into() });
    let saved = kitchen_client::DocInfo { unsaved: false, ..info };
    let (_, left) = again(&desk, &me, saved, &now, (&was, true)).await;
    assert!(left.unwrap().starts_with("0 of 1 edits were made again"));
}

/// Edits that could not be made again are asked about until the user answers.
#[gpui_kit::test]
fn edits_kept_aside_are_downloaded_or_discarded(cx: &mut TestAppContext) {
    let sorted = Sorted::new("kept");
    let path = sorted.sorting.as_path();
    let (_, state) = opened(cx, path);
    let mut log = Curation::default();
    log.push(CurationOp::Label { units: vec![0], label: "good".into() });
    let asked = |cx: &gpui_kit::App| {
        let all = super::unsaved_curations(&state.downgrade(), cx);
        all.iter().filter(|u| u.what.contains("kept.sorting.zarr")).count()
    };
    cx.update(|cx| {
        state.update(cx, |s, cx| {
            s.keep(path, "first".into(), log.clone(), cx);
            s.keep(path, "second".into(), log.clone(), cx);
        });
        assert_eq!((state.read(cx).kept(path), asked(cx)), (Some(("first", 1)), 1));
        state.update(cx, |s, cx| s.discard_kept(path, cx));
        assert_eq!(state.read(cx).kept(path), Some(("second", 1)));
        state.update(cx, |s, cx| s.download_kept(path, cx));
        assert_eq!((state.read(cx).kept(path), asked(cx)), (None, 0));
    });
    let file = std::fs::read(path.with_file_name("kept.sorting.zarr.unsaved-1.json")).unwrap();
    let file: dspk_synapse::curation::CurationFile = serde_json::from_slice(&file).unwrap();
    assert_eq!(Curation::from_file(file).ops, log.ops);
}
