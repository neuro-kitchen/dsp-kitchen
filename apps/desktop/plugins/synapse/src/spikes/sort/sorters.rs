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

    /// `Some(seconds)` from an input; empty: `None`.
    pub(super) fn seconds(input: &Entity<InputState>, cx: &App) -> Result<Option<f64>, String> {
        let text = input.read(cx).value().trim().to_string();
        if text.is_empty() {
            return Ok(None);
        }
        text.parse::<f64>()
            .ok()
            .filter(|v| v.is_finite() && *v >= 0.0)
            .map(Some)
            .ok_or_else(|| format!("{text:?} is not a number of seconds"))
    }

    /// The visible window becomes the part to sort.
    pub(super) fn use_visible_window(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let (start, win) = {
            let tl = &self.store.read(cx).timeline;
            let origin = view_signal(self.store.read(cx)).map_or(0.0, |v| v.1.start_time_sec);
            ((tl.window_start_sec - origin).max(0.0), tl.visible_window_sec)
        };
        self.start.update(cx, |i, cx| i.set_value(format!("{start:.3}"), window, cx));
        self.duration.update(cx, |i, cx| i.set_value(format!("{win:.3}"), window, cx));
    }
}
