//! Which units show on the traces: hidden ones (per sorting), and the ones a mode of the Spike
//! sorting workspace follows (its strip marks only those).

use std::collections::HashSet;
use std::path::PathBuf;

use dspk_app_api::navigation::route::Workspace;
use gpui_kit::Context;

use super::{SynapseEvent, SynapseState};
use crate::spikes::Mode;

impl SynapseState {
    /// The units `mode` is focused on (its trace strip marks only those).
    pub fn set_focus(&mut self, mode: Mode, units: Vec<usize>, cx: &mut Context<Self>) {
        if self.focus.get(&mode) == Some(&units) {
            return;
        }
        self.focus.insert(mode, units);
        self.store.update(cx, |s, cx| s.redraw(cx));
    }

    /// Whether unit `u` is marked on the traces of workspace `ws` (the Spike sorting workspace:
    /// the units its mode in front follows; elsewhere: the ones not hidden).
    pub(crate) fn shown_in(&self, ws: Workspace, path: &PathBuf, u: usize) -> bool {
        match (ws == Workspace::Sorting).then(|| self.focus.get(&self.mode)).flatten() {
            Some(f) => f.contains(&u),
            None => !self.is_hidden(path, u),
        }
    }

    pub fn is_hidden(&self, sorting: &PathBuf, unit: usize) -> bool {
        self.hidden.get(sorting).is_some_and(|h| h.contains(&unit))
    }

    /// Shows or hides `unit` of `sorting` on the traces.
    pub fn toggle_unit(&mut self, sorting: &PathBuf, unit: usize, cx: &mut Context<Self>) {
        let h = self.hidden.entry(sorting.clone()).or_default();
        if !h.remove(&unit) {
            h.insert(unit);
        }
        self.units_changed(cx);
    }

    /// Shows every unit (`all`) or none.
    pub fn show_all(&mut self, sorting: &PathBuf, all: bool, cx: &mut Context<Self>) {
        let n = self.sorting(sorting).map_or(0, |s| s.units.len());
        self.hidden.insert(sorting.clone(), if all { HashSet::new() } else { (0..n).collect() });
        self.units_changed(cx);
    }

    pub fn units_changed(&mut self, cx: &mut Context<Self>) {
        self.store.update(cx, |s, cx| s.redraw(cx));
        cx.emit(SynapseEvent::UnitsChanged);
        cx.notify();
    }
}
