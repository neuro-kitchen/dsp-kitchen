//! Sort from Explore's panel: the chosen sorter and probe on the view, the result linked to it.

use super::*;

/// Sorts `view` with sorter `sorter` and probe preset `probe` ([`SORTERS`], [`PROBES`]).
pub(super) fn start_sort(store: &Entity<Store>, view: &ViewDoc, sorter: usize, probe: usize, cx: &mut App) {
    let (key, name) = SORTERS[sorter];
    let processed = view.ops.iter().any(|o| o.enabled);
    let (recording, source) = if processed {
        let written = processed_path(&view.recording.path, &view.id);
        if !written.exists() {
            store.update(cx, |s, cx| {
                s.set_status(
                    format!(
                        "Write the processed recording of {} first (Output → Write): sorters read files",
                        view.name
                    ),
                    cx,
                )
            });
            return;
        }
        (written, None)
    } else {
        (view.recording.path.clone(), view.recording.source.clone())
    };
    let output = sort::sorting_path(&recording, key);
    if let Some(dir) = output.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    let req = SortRequest {
        sorter: key.to_string(),
        recording,
        source,
        probe: PROBES[probe].0.map(str::to_string),
        output,
        params: Vec::new(),
        start_sec: None,
        duration_sec: None,
    };
    let id = view.id.clone();
    store.update(cx, |s, cx| {
        s.start_job(
            format!("{name} on {}", view.name),
            move |send| sort::sort(&req, move |m| send(m)),
            move |s, path, cx| link(s, &id, path, cx),
            cx,
        );
    });
}
