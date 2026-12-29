//! The Spike sorting workspace: one tab, two modes. **Sort** runs the installed sorters on the
//! recording (or a part of it) and shows what they found, channel by channel; **Curate** judges
//! and edits a run's units (Phy style). Both show the same run, picked in the menu row; Curate
//! waits until there is a run (or a sorting opened on its own). Each mode keeps its layout and
//! keys; the one in front is remembered per recording.
//!
//! - [`header`]: in the menu row: the run, Open sorting…, Sort | Curate (right corner)
//! - [`runs`]: the recording's runs (session and disk) and their curation state
//! - [`mode`]: the modes, and opening the workspace in one
//! - [`sort`], [`curate`]: the two modes

pub mod curate;
pub mod header;
pub mod mode;
pub mod run_name;
pub mod runs;
pub mod sort;

use dspk_app_api::data::store::{AppEvent, Store};
use gpui_kit::{
    AppContext as _, Context, Entity, IntoElement, ParentElement as _, Render, Styled as _, Subscription, Window, div,
};

pub use mode::Mode;

use crate::{SynapseEvent, state};
use curate::CurationWorkspace;
use sort::SortingWorkspace;

pub struct SpikesWorkspace {
    store: Entity<Store>,
    sort: Entity<SortingWorkspace>,
    curate: Entity<CurationWorkspace>,
    /// The mode drawn last (its strip draws; the other's waits).
    drawn: Option<Mode>,
    _subs: Vec<Subscription>,
}

impl SpikesWorkspace {
    pub fn new(store: Entity<Store>, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let sort = cx.new(|cx| SortingWorkspace::new(store.clone(), window, cx));
        let curate = cx.new(|cx| CurationWorkspace::new(store.clone(), window, cx));
        let mut subs = vec![cx.subscribe(&store, |_, _, e: &AppEvent, cx| {
            if matches!(e, AppEvent::Document(_) | AppEvent::RecordingChanged | AppEvent::JobChanged) {
                cx.notify();
            }
        })];
        if let Some(st) = state(cx) {
            subs.push(cx.subscribe(&st, |_, _, e: &SynapseEvent, cx| {
                if matches!(
                    e,
                    SynapseEvent::ModeChanged
                        | SynapseEvent::RunsChanged
                        | SynapseEvent::SortingLoaded(_)
                        | SynapseEvent::Curated(_)
                ) {
                    cx.notify();
                }
            }));
            // Back from another program (`dspk sort` in a terminal): the runs looked for again
            subs.push(cx.observe_window_activation(window, move |_, window, cx| {
                if window.is_window_active() {
                    st.update(cx, |s, cx| s.refresh_runs(cx));
                }
            }));
        }
        Self { store, sort, curate, drawn: None, _subs: subs }
    }

    /// The mode in front draws its strip; the other's waits (the work pool stays free).
    fn front(&mut self, mode: Mode, cx: &mut Context<Self>) {
        if self.drawn == Some(mode) {
            return;
        }
        self.drawn = Some(mode);
        self.sort.update(cx, |w, cx| w.set_in_front(mode == Mode::Sort, cx));
        self.curate.update(cx, |w, cx| w.set_in_front(mode == Mode::Curate, cx));
    }
}

impl Render for SpikesWorkspace {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let mode = mode::shown(&self.store, cx);
        self.front(mode, cx);
        let body = match mode {
            Mode::Sort => self.sort.clone().into_any_element(),
            Mode::Curate => self.curate.clone().into_any_element(),
        };
        div().size_full().bg(dspk_app_api::ui::theme::color::chrome()).child(body)
    }
}
