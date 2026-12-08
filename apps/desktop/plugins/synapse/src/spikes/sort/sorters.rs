//! The installed sorter programs: installing them, what they run (`describe`), the inputs of
//! the chosen sorter's parameters, and the part of the recording to sort.

use super::*;

impl SortingWorkspace {
    /// Asks the installed program what it can run (in the background).
    /// Installs the sorter programs (in the background), then asks them what they run.
    pub(super) fn install_sorters(&mut self, cx: &mut Context<Self>) {
        self.installing = true;
        self.store.update(cx, |s, cx| s.set_status("Installing the sorter programs…", cx));
        let work = cx.background_spawn(async { sort::install() });
        self._install = Some(cx.spawn(async move |this, cx| {
            let installed = work.await;
            let _ = this.update(cx, |w, cx| {
                w.installing = false;
                let status = match &installed {
                    Ok(paths) => format!("Sorters installed: {} programs", paths.len()),
                    Err(e) => format!("Sorters not installed: {e}"),
                };
                w.store.update(cx, |s, cx| s.set_status(status, cx));
                w.describe(cx);
            });
        }));
        cx.notify();
    }

    pub(super) fn describe(&mut self, cx: &mut Context<Self>) {
        self.described = None;
        // A page served by a server: the sorters are the server's
        let work: Task<Result<sort::Described, String>> = if dspk_app_api::platform::remote::served() {
            cx.spawn(async move |_, _| {
                let reply = dspk_app_api::platform::remote::plugin_call(
                    dspk_electrophysiology::curation::service::PLUGIN,
                    "sorters",
                    Vec::new(),
                )
                .await
                .map_err(|e| format!("{e:#}"))?;
                let v: serde_json::Value =
                    serde_json::from_slice(&reply).map_err(|e| format!("the server's sorters: {e}"))?;
                sort::parse_describe(PathBuf::from("the server's sorter programs"), &v)
            })
        } else {
            cx.background_spawn(async { sort::describe() })
        };
        self._describe = Some(cx.spawn(async move |this, cx| {
            let d = work.await;
            let _ = this.update(cx, |w, cx| {
                w.described = Some(d);
                w.inputs_for.clear();
                cx.notify();
            });
        }));
    }

    /// Inputs for the chosen sorter's parameters (rebuilt when it changes).
    pub(super) fn sync_inputs(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some(Ok(d)) = &self.described else { return };
        let Some(s) = d.sorters.get(self.sorter) else { return };
        if self.inputs_for == s.name {
            return;
        }
        self.inputs_for = s.name.clone();
        self.inputs = s
            .params
            .iter()
            .map(|p| {
                let hint = if p.choices.is_empty() {
                    p.default.clone()
                } else {
                    format!("{} ({})", p.default, p.choices.join(" / "))
                };
                (
                    p.clone(),
                    cx.new(|cx| {
                        InputState::new(window, cx).placeholder(if hint.is_empty() {
                            "unset".to_string()
                        } else {
                            hint
                        })
                    }),
                )
            })
            .collect();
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
