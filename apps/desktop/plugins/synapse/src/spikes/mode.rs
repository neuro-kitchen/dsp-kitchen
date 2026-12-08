//! The two modes of the Spike sorting workspace: Sort (run sorters, look at what they found)
//! and Curate (judge and edit a run's units). The mode is the plugin's state, so Explore's
//! panel and the commands can open Curate; it is remembered per recording.

use dspk_app_api::data::store::Store;
use dspk_app_api::navigation::route::Workspace;
use gpui_kit::{App, Entity};

use crate::state;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Mode {
    #[default]
    Sort,
    Curate,
}

impl Mode {
    pub fn title(self) -> &'static str {
        match self {
            Mode::Sort => "Sort",
            Mode::Curate => "Curate",
        }
    }

    /// The id its strip's trace views had when Sorting and Curation were two workspaces (their
    /// `Workspace` numbers), so saved strip views keep their place.
    pub fn strip_slot(self) -> u64 {
        match self {
            Mode::Sort => 1,
            Mode::Curate => 3,
        }
    }
}

/// The mode to show: the plugin's, Curate only once there is something to curate.
pub fn shown(store: &Entity<Store>, cx: &App) -> Mode {
    let mode = state(cx).map_or(Mode::Sort, |s| s.read(cx).mode);
    if mode == Mode::Curate && super::runs::shown(cx).is_none() && super::runs::runs(store, cx).is_empty() {
        Mode::Sort
    } else {
        mode
    }
}

/// Sets the workspace's mode (it shows when the workspace is in front).
pub fn set(mode: Mode, cx: &mut App) {
    if let Some(st) = state(cx) {
        st.update(cx, |s, cx| s.set_mode(mode, cx));
    }
}

/// Shows the Spike sorting workspace in `mode`.
pub fn open(store: &Entity<Store>, mode: Mode, cx: &mut App) {
    set(mode, cx);
    store.update(cx, |s, cx| s.set_workspace(Workspace::Sorting, cx));
}

/// Shows the workspace in Curate mode (what "Curate", "Open in Curation" and opening a sorting do).
pub fn open_curate(store: &Entity<Store>, cx: &mut App) {
    open(store, Mode::Curate, cx);
}
