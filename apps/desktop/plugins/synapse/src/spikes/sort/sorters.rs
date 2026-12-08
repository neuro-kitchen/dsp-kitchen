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
            match st.active_view().map(|v| v.recording.path.clone()) {
                Some(path) => dspk_app_api::ui::range::choices(st, &path),
                None => (Vec::new(), None, None),
            }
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
