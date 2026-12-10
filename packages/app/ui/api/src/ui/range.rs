//! What the range chooser ([`kitchen_ui::range_input::RangeInput`]) offers for a recording:
//! its epochs (label, kind colour, times), the window shown when it is the open recording, and
//! its length. Sort, the Pipeline's sources and any other part of the app ask here.

use std::path::Path;

use kitchen_ui::range_input::RangeEpoch;

use crate::data::store::Store;

/// (epochs, window shown, length) of `recording`; times in s from its start. The window and
/// length are known only while it is the open recording.
pub fn choices(store: &Store, recording: &Path) -> (Vec<RangeEpoch>, Option<(f64, f64)>, Option<f64>) {
    let epochs = store
        .doc
        .epochs
        .iter()
        .filter(|e| e.recording == recording)
        .map(|e| RangeEpoch {
            name: e.name.clone().into(),
            kind: e.kind.clone().into(),
            color: super::theme::epoch_color(&e.kind),
            start: e.start_sec,
            end: e.end_sec,
        })
        .collect();
    let open = store.active_view().filter(|v| v.recording.path == recording);
    let (window, length) = match open {
        Some(v) => {
            let origin = store.sources().map(|s| s.get(&store.view_source(v)).start_time_sec).unwrap_or(0.0);
            let tl = &store.timeline;
            let a = (tl.window_start_sec - origin).max(0.0);
            (Some((a, a + tl.visible_window_sec)), Some(tl.total_duration_sec))
        }
        None => (None, None),
    };
    (epochs, window, length)
}
