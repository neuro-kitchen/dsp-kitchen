//! The installed sorter programs as Sort sees them (the plugin's state asks and installs), and
//! the part of the recording to sort.

use super::*;

impl SortingWorkspace {
    /// Installs the sorter programs (the plugin's state does; Sort follows its answer).
    pub(super) fn install_sorters(&mut self, cx: &mut Context<Self>) {
        if let Some(st) = state(cx) {
            st.update(cx, |s, cx| s.install_sorters(cx));
        }
    }

    /// Asks the sorter programs again.
    pub(super) fn describe(&mut self, cx: &mut Context<Self>) {
        if let Some(st) = state(cx) {
            st.update(cx, |s, cx| s.describe_sorters(cx));
        }
    }

    /// Takes the state's answer (what the programs run, whether they are being installed).
    pub(super) fn sync_sorters(&mut self, cx: &mut Context<Self>) {
        let Some(st) = state(cx) else { return };
        let (d, installing) = {
            let s = st.read(cx);
            (s.sorters.clone(), s.installing)
        };
        if self.described != d {
            self.described = d;
            self.inputs_for.clear();
        }
        self.installing = installing;
        cx.notify();
    }

    /// Gives the range chooser what there is: the recording's epochs, the window shown (from the
    /// recording's start) and its length.
    pub(super) fn sync_range(&mut self, cx: &mut Context<Self>) {
        let (epochs, window, duration) = {
            let st = self.store.read(cx);
            let path = st.active_view().map(|v| v.recording.path.clone());
            let epochs: Vec<RangeEpoch> = st
                .doc
                .epochs
                .iter()
                .filter(|e| path.as_ref() == Some(&e.recording))
                .map(|e| RangeEpoch {
                    name: e.name.clone().into(),
                    kind: e.kind.clone().into(),
                    color: dspk_app_api::ui::theme::epoch_color(&e.kind),
                    start: e.start_sec,
                    end: e.end_sec,
                })
                .collect();
            let tl = &st.timeline;
            let origin = view_signal(st).map_or(0.0, |v| v.1.start_time_sec);
            let a = (tl.window_start_sec - origin).max(0.0);
            let window = path.is_some().then_some((a, a + tl.visible_window_sec));
            (epochs, window, path.is_some().then_some(tl.total_duration_sec))
        };
        self.range.update(cx, |r, cx| {
            r.set_epochs(epochs, cx);
            r.set_window(window, cx);
            r.set_duration(duration, cx);
        });
    }

    /// The part to sort: start (none: the beginning) and duration (none: to the end).
    pub(super) fn part(&self, cx: &App) -> Result<(Option<f64>, Option<f64>), String> {
        let (a, b) = self.range.read(cx).range(cx)?;
        Ok((Some(a).filter(|a| *a > 0.0), b.map(|b| (b - a).max(0.0))))
    }
}
