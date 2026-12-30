//! Views of a small recording: by the program itself and through the runtime.

use std::sync::Arc;
use std::time::Duration;

use dspk::view::{Envelope, View};
use dspk_ops::base::{ComputeTarget, RecordingInfo, device};
use kitchen_client::{
    Answer, Cancel, Change, Overview, Processing, Request, Runtime as _, RuntimeError, SourceView, ViewBlock, Watched,
};
use serde_json::json;

use crate::Core;
use crate::tests::{Folder, ana};

/// Channels `rows` of `day/rec.bin`: channel 0 counts up from 0, channel 1 is its negative.
fn view(rows: &[u32], start: u64, end: u64, width: u32) -> SourceView {
    SourceView { path: "day/rec.bin".into(), rows: rows.to_vec(), start, end, width, ..Default::default() }
}

fn scaled() -> Processing {
    Processing { rows: vec![0, 1], nodes: vec![json!({ "op": "scale", "alpha": 2.0, "beta": 1.0 })] }
}

#[test]
fn a_view_through_the_runtime_is_the_one_the_program_draws() {
    let folder = Folder::new("views");
    let core = Core::new(&folder.0, Vec::new()).unwrap();
    let blocks = vec![ViewBlock { rows: vec![0], start: 998, end: 1000, width: 4 }];
    let asked = SourceView { blocks, ..view(&[1, 0], 10, 12, 100) };
    let seen = core.local().view_source(&ana(), asked, &Cancel::default()).unwrap();
    assert_eq!((seen.reduced, seen.complete, seen.shape), (false, true, vec![2, 2]));
    assert_eq!(seen.values, [-10.0, -11.0, 10.0, 11.0], "in the order asked for");
    assert_eq!((seen.blocks.len(), seen.blocks[0].values.as_slice()), (1, [998.0, 999.0].as_slice()));

    let path = folder.0.join("day/rec.bin");
    let signal = core.views().signal(&path, "", None).unwrap();
    signal.prepare(0, 1000).unwrap();
    let mut drawn = Envelope::Samples(Vec::new());
    signal.view(&View { channels: vec![0, 1], start: 0, end: 1000, width: 3 }, &mut drawn).unwrap();
    let Envelope::Columns { values, complete: true } = drawn else { panic!("not whole columns") };
    let wide = core.local().view_source(&ana(), view(&[0, 1], 0, 1000, 3), &Cancel::default()).unwrap();
    assert_eq!((wide.reduced, wide.complete, wide.shape), (true, true, vec![2, 3, 2]));
    assert_eq!(wide.values, values.into_flattened(), "one overview for both");
}

#[test]
fn a_chain_is_one_object_for_whoever_asks() {
    let folder = Folder::new("chain");
    let core = Core::new(&folder.0, Vec::new()).unwrap();
    let path = folder.0.join("day/rec.bin");
    device::with_target(ComputeTarget::Cpu, || {
        let steps = scaled();
        let signal = core.views().signal(&path, "", Some(&steps)).unwrap();
        assert!(Arc::ptr_eq(&signal, &core.views().signal(&path, "", Some(&steps)).unwrap()));
        let asked = SourceView { processing: Some(steps), ..view(&[1], 3, 5, 10) };
        let seen = core.local().view_source(&ana(), asked, &Cancel::default()).unwrap();
        assert_eq!(seen.values, [-5.0, -7.0]);
        let none = Processing { rows: vec![], nodes: vec![] };
        let stored = core.views().signal(&path, "", Some(&none)).unwrap();
        assert!(Arc::ptr_eq(&stored, &core.views().signal(&path, "", None).unwrap()), "no steps: as stored");
        let missing = Processing { rows: vec![7], ..scaled() };
        assert!(matches!(core.views().signal(&path, "", Some(&missing)), Err(RuntimeError::Invalid(_))));
    });
}

#[test]
fn a_view_that_is_not_there_or_not_wanted_is_refused() {
    let folder = Folder::new("refused");
    let core = Core::new(&folder.0, Vec::new()).unwrap();
    let ask = |view: SourceView, cancel: &Cancel| core.local().view_source(&ana(), view, cancel);
    let now = Cancel::default();
    for (what, outside) in [
        ("a channel", view(&[2], 0, 10, 10)),
        ("the end", view(&[0], 990, 1001, 10)),
        ("twice", view(&[0, 0], 0, 10, 10)),
    ] {
        assert!(matches!(ask(outside, &now), Err(RuntimeError::Invalid(_))), "{what}");
    }
    let late = Cancel::default();
    late.cancel();
    assert!(matches!(ask(view(&[0], 0, 10, 10), &late), Err(RuntimeError::Io(_))));
}

#[test]
fn whoever_watches_an_overview_hears_when_it_is_whole() {
    let folder = Folder::new("overview");
    let core = Core::new(&folder.0, Vec::new()).unwrap();
    let overview = Overview { path: "day/rec.bin".into(), ..Default::default() };
    let watch = || Watched { overviews: vec![overview.clone()], ..Default::default() };
    // Two of them: the signal is listened to once
    let subscribed = [(); 2].map(|()| core.local().subscribe_from_client(&ana(), watch()).unwrap());
    for events in &subscribed {
        loop {
            let event = events.recv_timeout(Duration::from_secs(60)).expect("an event");
            let Change::Overview { of: 0, state } = event.change else { panic!("{event:?}") };
            assert_eq!(state.total, 1000);
            if state.is_whole() {
                assert!(state.built.iter().all(|&built| built));
                break;
            }
        }
    }
    // Watched again: where it is, at once
    let again = core.local().subscribe(&ana(), watch()).unwrap();
    let first = again.recv_timeout(Duration::from_secs(60)).expect("an event");
    assert!(matches!(first.change, Change::Overview { state, .. } if state.is_whole()));
}

#[test]
fn a_signal_is_described_exactly() {
    let folder = Folder::new("info");
    let core = Core::new(&folder.0, Vec::new()).unwrap();
    let ask = |path: &str| {
        let request = Request::AppCall { method: "recording.info".into(), body: json!({ "path": path }) };
        core.local().call_from_client(&ana(), request)
    };
    let Answer::AppAnswer { body } = ask("day/rec.bin").unwrap() else { panic!("not an answer") };
    let info: RecordingInfo = serde_json::from_value(body["info"].clone()).unwrap();
    let signal = core.views().signal(&folder.0.join("day/rec.bin"), "", None).unwrap();
    assert_eq!(&info, signal.info());
    assert!(matches!(ask("../rec.bin"), Err(RuntimeError::Forbidden(_))));
}
