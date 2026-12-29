//! Sort mode of the Spike sorting workspace (Plexon Offline Sorter style): run the installed sorters on the active
//! view, or on a part of it, and look at what they found, channel by channel.
//!
//! - Left, the control grid: the sorter (the ones the sorter programs' `describe` lists), the part
//!   of the recording (whole, visible, an epoch or custom: a short run first), the probe, and every parameter of
//!   the sorter with its default shown (typed values replace it); Run.
//! - Centre: the view's runs (each sort made here; click one to show it, everywhere), the units
//!   of the selected channel as cards (waveform mean ± sd, ISI, spikes) and their clusters
//!   (PC1 · PC2 of the channel's spikes, unsorted grey).
//! - Right: the sorter's parameters, and the view's runs (newest first; click one to show it).
//! - Bottom: the strip (the channel's traces or a raster over the shared timeline).
//!
//! Judging and editing units (labels, merges) is Curate mode's ([`crate::spikes::curate`]).

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;

use dspk_app_api::data::jobs::processed_path;
use dspk_app_api::data::remote;
use dspk_app_api::data::store::{AppEvent, Store};
use dspk_app_api::platform::remote as remote_page;
use dspk_app_api::screens::explore::trace::trace_panel::color;
use dspk_app_api::ui::widgets::{EmptyState, MenuSelect, Section, row};
use dspk_electrophysiology::curation::channel::{ChannelCall, ChannelRequest, ChannelUnits, UnitWave, channel_units};
use dspk_electrophysiology::curation::service;
use dspk_electrophysiology::sorting::describe::{Described, Param};
use dspk_electrophysiology::sorting::request::PROBES;
use dspk_session::command::SessionCommand;
use gpui_kit::component::button::{Button, ButtonVariants as _};
use gpui_kit::component::input::{Input, InputState};
use gpui_kit::component::{
    ActiveTheme as _, Disableable as _, Icon, IconName, Selectable as _, Sizable as _, h_flex, v_flex,
};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::{
    AnyElement, App, AppContext as _, Context, DragMoveEvent, Entity, FontWeight, InteractiveElement as _, IntoElement,
    ParentElement as _, Render, RenderImage, SharedString, StatefulInteractiveElement as _, Styled as _, Subscription,
    Task, Window, div, img, px,
};
use kitchen_ui::range_input::{RangeChanged, RangeInput};

use crate::sorting::{SortingData, compute_isi_histogram, write_start_sec};
use crate::strip::{BottomStrip, view_signal};
use crate::table::{self, TableEvent, TableView};
use crate::templates::TemplateGrid;
use crate::{ID, SynapseEvent, plots, plugin_data, runs_of, sorting_of, state};
use dspk_app_api::ui::theme::palette::Palette;
use dspk_app_api::ui::theme::{PANE_GAP, RADIUS_LG};
use dspk_app_api::ui::widgets::{PaneResize, PaneSide, RAIL_W, follow_pane_drag, pane_edge, rail, toggle_item};

mod compare;
mod params;
mod params_panel;
mod presets_panel;
mod render;
mod run;
mod sorters;
mod units;

/// Widths of the side columns (logical px), card size (logical and rendered px).
const LEFT_W: f32 = 300.;
const RIGHT_W: f32 = 300.;
/// The channel table's width in the Channels tab.
const CHANNELS_W: f32 = 260.;
const CARD_W: f32 = 200.;
const CARD_IMG_H: f32 = 120.;
const CARD_PX: (u32, u32) = (400, 240);
const CLUSTER_PX: (u32, u32) = (640, 480);
/// Spikes per unit read for the cards and clusters; units per channel shown.
const SPIKES_PER_UNIT: usize = 200;
const MAX_CARDS: usize = 12;
/// ISI of the cards: 0–30 ms in 0.5 ms bins, refractory period marked.
const ISI_MAX_MS: f64 = 30.0;
const ISI_BIN_MS: f64 = 0.5;
const REFRACTORY_MS: f64 = 1.5;
/// Default part of the recording for a first run (s).
const DEFAULT_DURATION_SEC: f64 = 60.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CenterTab {
    Channel,
    Templates,
    Compare,
}

/// The right panel's tabs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RightTab {
    Parameters,
    Runs,
}

pub struct SortingWorkspace {
    store: Entity<Store>,
    /// Why the last Run did not start, shown under the button (cleared by the next one).
    run_error: Option<String>,
    /// The same sorter already sorted the same part: that run and when (asked before running
    /// again); `rerun` set: the next Run goes ahead.
    rerun_ask: Option<(PathBuf, Option<String>)>,
    rerun: bool,
    strip: Entity<BottomStrip>,
    described: Option<Result<Described, String>>,
    /// Index into the described sorters.
    sorter: usize,
    /// The sorter's parameters and their inputs (empty: the default).
    inputs: Vec<params::ParamInput>,
    /// Whether a redraw of the Run card is due.
    ticking: bool,
    /// Whether the Run card shows the program's log.
    show_log: bool,
    inputs_for: String,
    /// The part of the recording to sort (whole, visible, an epoch, custom).
    range: Entity<RangeInput>,
    /// The channels' table, and the channel of each of its rows.
    table: Entity<TableView>,
    rows: Vec<(usize, usize)>,
    /// The channel whose units show (the sorting's channel numbering).
    channel: Option<usize>,
    cards: Vec<(usize, Arc<RenderImage>)>,
    clusters: Option<Arc<RenderImage>>,
    computing: bool,
    /// The sorting the cards were made for.
    shown: Option<*const SortingData>,
    tab: CenterTab,
    right_tab: RightTab,
    /// The parameters' search, and whether only the changed ones are listed.
    param_search: Entity<InputState>,
    /// The name a preset is saved under.
    preset_name: Entity<InputState>,
    /// The Runs tab's search and order.
    runs_query: Entity<InputState>,
    runs_order: crate::spikes::runs::RunOrder,
    changed_only: bool,
    /// A run's changed parameters to put in the inputs at the next draw (Reuse).
    reusing: Option<Vec<(String, String)>>,
    grid: Entity<TemplateGrid>,
    /// The templates picked in the grid (the first leads).
    focused: Vec<usize>,
    /// The run compared with the shown one, and the matches found (unit of the shown run, unit
    /// of the other, agreement).
    compare_with: Option<PathBuf>,
    matches: Option<(PathBuf, PathBuf, Vec<(usize, usize, f32)>)>,
    _compare: Option<Task<()>>,
    /// How the settings of the two runs compared differ.
    differences: Option<compare::Differences>,
    /// Installing the sorters program, and the task doing it.
    installing: bool,
    _work: Option<Task<()>>,
    _subs: Vec<Subscription>,
}

impl SortingWorkspace {
    pub fn new(store: Entity<Store>, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let strip = cx.new(|cx| BottomStrip::new(store.clone(), crate::spikes::Mode::Sort, cx));
        let me = cx.weak_entity();
        let grid = cx.new(|_| {
            TemplateGrid::new(std::rc::Rc::new(move |u, add, _, cx| {
                let _ = me.update(cx, |w, cx| w.focus_unit(u, add, cx));
            }))
        });
        let range = cx.new(|cx| RangeInput::new(Some(DEFAULT_DURATION_SEC), window, cx));
        let param_search = cx.new(|cx| InputState::new(window, cx).placeholder("Search parameters"));
        let preset_name = cx.new(|cx| InputState::new(window, cx).placeholder("Preset name"));
        let runs_query = cx.new(|cx| InputState::new(window, cx).placeholder("Find a run"));
        let table = cx.new(|cx| {
            let mut t = TableView::new("sorting-channels").with_options(table::channels_options());
            t.set_spec(table::channels_spec(), cx);
            t
        });
        let mut subs = vec![cx.subscribe(&store, |this, _, e: &AppEvent, cx| match e {
            AppEvent::Document(_) | AppEvent::RecordingChanged => {
                this.refresh(cx);
                this.sync_range(cx);
                this.update_differences(false, cx);
            }
            AppEvent::WindowMoved => this.sync_range(cx),
            AppEvent::JobChanged => cx.notify(),
            _ => {}
        })];
        subs.push(cx.subscribe(&range, |_, _, _: &RangeChanged, cx| cx.notify()));
        subs.push(cx.subscribe(&param_search, |_, _, _: &gpui_kit::component::input::InputEvent, cx| cx.notify()));
        subs.push(cx.subscribe(&preset_name, |_, _, _: &gpui_kit::component::input::InputEvent, cx| cx.notify()));
        subs.push(cx.subscribe(&runs_query, |_, _, _: &gpui_kit::component::input::InputEvent, cx| cx.notify()));
        subs.push(cx.subscribe(&table, |this, _, e: &TableEvent, cx| {
            if let TableEvent::RowsSelected(rows) = e
                && let Some(&(channel, _)) = rows.first().and_then(|&r| this.rows.get(r))
            {
                this.pick_channel(channel, cx);
            }
        }));
        if let Some(st) = state(cx) {
            subs.push(cx.subscribe(&st, |this, _, e: &SynapseEvent, cx| {
                if matches!(e, SynapseEvent::SortingLoaded(_) | SynapseEvent::Curated(_)) {
                    this.refresh(cx);
                    this.update_compare(cx);
                }
                // A run's record may have been written since
                if matches!(e, SynapseEvent::RunsChanged) {
                    this.update_differences(true, cx);
                    cx.notify();
                }
                if matches!(e, SynapseEvent::SortersChanged) {
                    this.sync_sorters(cx);
                }
            }));
        }
        let mut this = Self {
            store,
            strip,
            described: None,
            sorter: 0,
            inputs: Vec::new(),
            ticking: false,
            show_log: false,
            inputs_for: String::new(),
            range,
            table,
            rows: Vec::new(),
            channel: None,
            cards: Vec::new(),
            clusters: None,
            computing: false,
            shown: None,
            tab: CenterTab::Channel,
            right_tab: RightTab::Parameters,
            param_search,
            preset_name,
            runs_query,
            runs_order: Default::default(),
            changed_only: false,
            reusing: None,
            grid,
            focused: Vec::new(),
            run_error: None,
            rerun_ask: None,
            rerun: false,
            compare_with: None,
            matches: None,
            _compare: None,
            differences: None,
            installing: false,
            _work: None,
            _subs: subs,
        };
        this.sync_sorters(cx);
        this.sync_range(cx);
        this.refresh(cx);
        this
    }

    /// In front (its strip draws) or behind Curate.
    pub fn set_in_front(&mut self, front: bool, cx: &mut Context<Self>) {
        self.strip.update(cx, |s, cx| s.set_active(front, cx));
    }

    fn sorting(&self, cx: &App) -> Option<Arc<SortingData>> {
        state(cx)?.read(cx).active_sorting(cx)
    }

    /// The channel to show, the cards and clusters when the sorting changed.
    fn refresh(&mut self, cx: &mut Context<Self>) {
        let sorting = self.sorting(cx);
        let ptr = sorting.as_ref().map(Arc::as_ptr);
        if ptr != self.shown {
            self.shown = ptr;
            if let Some(s) = &sorting {
                if !self.channel.is_some_and(|c| s.alive().any(|u| s.units[u].info.primary_channel == c)) {
                    self.channel =
                        s.alive().max_by_key(|&u| s.units[u].info.num_spikes).map(|u| s.units[u].info.primary_channel);
                }
            }
            self.focused.clear();
            self.refresh_table(cx);
            self.compute(cx);
            self.sync_grid(cx);
        }
        cx.notify();
    }
}
