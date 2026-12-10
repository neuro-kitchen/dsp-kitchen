//! The bottom strip of the Spike sorting workspace's two modes: Explore's own trace view (the same
//! renderer, gain, channel scrolling, drag and Ctrl+wheel zoom, raster) over the app's one
//! timeline, pinned to the channels of the units the workspace is focused on, with only those
//! units' spikes coloured; under it an overview of the whole recording (the window as a frame,
//! the focused units' spikes as ticks; click to jump). Previous / next go to the lead unit's
//! spikes. It renders only while its workspace is in front.

use std::cell::Cell;
use std::rc::Rc;
use std::sync::Arc;

use dspk::view::SignalBackend;
use dspk_app_api::data::recording::Dataset;
use dspk_app_api::data::store::{AppEvent, Store, duration};
use dspk_app_api::navigation::route::Workspace;
use dspk_app_api::screens::explore::TraceVm;
use dspk_app_api::screens::explore::trace::renderer::{ColorBy, TimeViewKind};
use dspk_app_api::screens::explore::trace::trace_panel::{TracePanel, color};
use dspk_app_api::ui::widgets::{PaneSide, pane_edge};
use dspk_app_api::ui::theme::{PANE_GAP, RADIUS_LG};
use dspk_app_api::ui::widgets::icon_button;
use gpui_kit::component::button::{Button, ButtonVariants as _};
use gpui_kit::component::{ActiveTheme as _, IconName, Selectable as _, Sizable as _, h_flex, v_flex};
use gpui_kit::{
    AppContext as _, Bounds, Context, Entity, InteractiveElement as _, IntoElement, MouseButton, ParentElement as _,
    Pixels, Render, Styled as _, Subscription, WeakEntity, Window, canvas, div, fill, point, px, size,
};

use crate::spikes::Mode;
use crate::state;

mod overview;
mod render;

/// Heights (logical px): the open strip, its header, the overview.
pub const STRIP_H: f32 = 260.;
const HEADER_H: f32 = 32.;
const OVERVIEW_H: f32 = 24.;
/// At most this many channels pinned to the strip.
const MAX_CHANNELS: usize = 12;
/// Window shown around a spike reached with previous / next (s), when the window is longer.
const SPIKE_WINDOW_SEC: f64 = 0.2;
/// Ticks per unit on the overview.
const TICKS_PER_UNIT: usize = 4000;
/// Trace view ids of the strips (Explore numbers its views from 1).
const STRIP_VIEW_ID: u64 = 1 << 40;
const STRIP_RASTER_ID: u64 = (1 << 40) + 1024;

pub struct BottomStrip {
    store: Entity<Store>,
    /// The mode it belongs to (its trace views' ids and the units it focuses on).
    mode: Mode,
    vm: Entity<TraceVm>,
    panel: Entity<TracePanel>,
    raster_vm: Entity<TraceVm>,
    raster_panel: Entity<TracePanel>,
    pub open: bool,
    show_traces: bool,
    show_raster: bool,
    /// Units followed (the first leads) and their channels.
    units: Vec<usize>,
    channels: Vec<usize>,
    overview: Rc<Cell<Bounds<Pixels>>>,
    _subs: Vec<Subscription>,
}

/// The active view's signal (its processed preview when it has ops), dataset and source.
pub fn view_signal(store: &Store) -> Option<(Arc<dyn SignalBackend>, Arc<Dataset>, String)> {
    let view = store.active_view()?;
    let source = store.view_source(view);
    let dataset = store.sources()?.get(&source);
    let signal = store.signal_for(&source).unwrap_or_else(|| dataset.signal().clone());
    Some((signal, dataset, source))
}

impl BottomStrip {
    pub fn new(store: Entity<Store>, mode: Mode, cx: &mut Context<Self>) -> Self {
        let source = store.read(cx).sources().map(|s| s.default_entry().id.clone()).unwrap_or_default();
        let id = STRIP_VIEW_ID + mode.strip_slot();
        let vm = cx.new(|cx| {
            let mut vm = TraceVm::new(store.clone(), id, TimeViewKind::Traces, &source, cx);
            vm.set_home(Workspace::Sorting, cx);
            vm.set_spikes(true, cx);
            // Keep background traces neutral grey at all zoom levels (never recolour past the overlay window threshold)
            vm.set_color_by(ColorBy::Single, cx);
            vm
        });
        let panel = cx.new(|cx| TracePanel::new(vm.clone(), WeakEntity::new_invalid(), cx));
        let rid = STRIP_RASTER_ID + mode.strip_slot();
        let raster_vm = cx.new(|cx| {
            let mut vm = TraceVm::new(store.clone(), rid, TimeViewKind::Raster, &source, cx);
            vm.set_home(Workspace::Sorting, cx);
            vm.set_spikes(true, cx);
            vm
        });
        let raster_panel = cx.new(|cx| TracePanel::new(raster_vm.clone(), WeakEntity::new_invalid(), cx));
        let subs = vec![cx.subscribe(&store, |_, _, e: &AppEvent, cx| {
            if matches!(e, AppEvent::WindowMoved | AppEvent::RecordingChanged | AppEvent::WorkspaceChanged) {
                cx.notify();
            }
        })];
        Self {
            store,
            mode,
            vm,
            panel,
            raster_vm,
            raster_panel,
            open: true,
            show_traces: true,
            show_raster: false,
            units: Vec::new(),
            channels: Vec::new(),
            overview: Rc::new(Cell::new(Bounds::default())),
            _subs: subs,
        }
    }

    /// Draws only while its mode is in front (the other mode's strip waits).
    pub fn set_active(&mut self, active: bool, cx: &mut Context<Self>) {
        self.vm.update(cx, |vm, cx| vm.set_active(active, cx));
        self.raster_vm.update(cx, |vm, cx| vm.set_active(active, cx));
    }

    /// Switches the strip's recording source (e.g. when the user picks a source in Curation).
    pub fn set_source(&mut self, source: &str, cx: &mut Context<Self>) {
        self.vm.update(cx, |vm, cx| vm.set_source(source, cx));
        self.raster_vm.update(cx, |vm, cx| vm.set_source(source, cx));
        cx.notify();
    }

    /// Follow `units` (the first leads): their channels pinned, only their spikes coloured.
    pub fn set_focus(&mut self, units: Vec<usize>, channels: Vec<usize>, cx: &mut Context<Self>) {
        if units == self.units && channels == self.channels {
            return;
        }
        self.units = units.clone();
        self.channels = channels.clone();
        if let Some(st) = state(cx) {
            let mode = self.mode;
            st.update(cx, |s, cx| s.set_focus(mode, units, cx));
        }
        let mut pinned = channels;
        pinned.truncate(MAX_CHANNELS);
        self.vm.update(cx, |vm, cx| {
            vm.set_pinned_selection(true, cx);
            if !pinned.is_empty() {
                vm.set_selection(pinned.clone(), cx);
            }
        });
        self.raster_vm.update(cx, |vm, cx| {
            vm.set_pinned_selection(true, cx);
            if !pinned.is_empty() {
                vm.set_selection(pinned, cx);
            }
        });
        cx.notify();
    }

    fn toggle_traces(&mut self, cx: &mut Context<Self>) {
        if self.show_traces && !self.show_raster {
            return;
        }
        self.show_traces = !self.show_traces;
        cx.notify();
    }

    fn toggle_raster(&mut self, cx: &mut Context<Self>) {
        if self.show_raster && !self.show_traces {
            return;
        }
        self.show_raster = !self.show_raster;
        cx.notify();
    }

    pub fn toggle_open(&mut self, cx: &mut Context<Self>) {
        self.open = !self.open;
        cx.notify();
    }

    /// The window around the lead unit's next (or previous) spike from the window's centre.
    pub fn step_spike(&mut self, forward: bool, cx: &mut Context<Self>) {
        let Some(&lead) = self.units.first() else { return };
        let Some(sorting) = state(cx).and_then(|st| st.read(cx).active_sorting(cx)) else { return };
        let Some(start) = view_signal(self.store.read(cx)).map(|v| v.1.start_time_sec) else { return };
        let (w0, win) = {
            let tl = &self.store.read(cx).timeline;
            (tl.window_start_sec, tl.visible_window_sec)
        };
        let centre = w0 + win / 2.0;
        let times = sorting.unit_times(lead);
        let t_of = |t: u64| start + t as f64 / sorting.sample_rate;
        let eps = 1.0 / sorting.sample_rate;
        let hit = if forward {
            times.iter().map(|&t| t_of(t)).find(|&t| t > centre + eps)
        } else {
            times.iter().rev().map(|&t| t_of(t)).find(|&t| t < centre - eps)
        };
        if let Some(t) = hit {
            let win = win.min(SPIKE_WINDOW_SEC);
            self.store.update(cx, |s, cx| s.set_window(t - win / 2.0, t + win / 2.0, cx));
        }
    }
}
