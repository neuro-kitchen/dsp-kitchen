//! Which units show on the traces: in the Spike sorting workspace, the ones its mode follows.

use dspk_app_api::navigation::route::Workspace;
use gpui_kit::Context;

use super::SynapseState;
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
    /// the units its mode in front follows; elsewhere: every unit).
    pub(crate) fn shown_in(&self, ws: Workspace, u: usize) -> bool {
        match (ws == Workspace::Sorting).then(|| self.focus.get(&self.mode)).flatten() {
            Some(f) => f.contains(&u),
            None => true,
        }
    }
}
