//! The Curation workspace (Phy style): the active view's sorting in views the user arranges, its
//! units judged and edited. Every view is a dock panel (drag a tab to snap it beside, under or
//! into another; close it), the Views menu toggles each one, the Layout menu applies a grid.
//! Views: the unit table (kitchen-table: sort by any column, filter by label), the selected
//! units' waveforms, their features (PC1 vs PC2), autocorrelogram, ISI, amplitude over time, the
//! lead unit's template, and the units most similar to it (template similarity: merge
//! candidates). Under them the bottom strip: the lead unit's channels over the shared timeline
//! (or a raster), previous / next spike.
//!
//! Editing, as in Phy: label the selected units good / mua / noise (Alt+G, Alt+M, Alt+N), merge
//! them (G), undo / redo (Ctrl+Z, Ctrl+Shift+Z), save (Ctrl+S) — a log inside the
//! `.sorting.zarr` ([`crate::curation`]); the sorter's arrays are never rewritten.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use dspk_app_api::data::store::{AppEvent, Store};
use dspk_app_api::screens::explore::trace::trace_panel::color;
use dspk_app_api::ui::theme::{PANE_GAP, RADIUS_LG};
use dspk_app_api::ui::widgets::{EmptyState, icon_button};
use gpui_kit::base::dock::{DockArea, DockLayout, Panel as BasePanel, PanelEvent};
use gpui_kit::component::button::{Button, ButtonVariants as _};
use gpui_kit::component::dock::{DockSkin, Panel, panel_handle};
use gpui_kit::component::menu::{DropdownMenu as _, PopupMenu, PopupMenuItem};
use gpui_kit::component::{ActiveTheme as _, Disableable as _, Icon, IconName, Sizable as _, h_flex, v_flex};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::{
    AnyElement, App, AppContext as _, Context, Entity, EventEmitter, FocusHandle, Focusable, FontWeight,
    InteractiveElement as _, IntoElement, KeyDownEvent, ParentElement as _, Render, SharedString,
    StatefulInteractiveElement as _, Styled as _, Subscription, Task, WeakEntity, Window, div, px,
};

use dspk_electrophysiology::curation::charts::ChartGrid;
use crate::curation::{CurationOp, LABELS, next_unit_id, similar};
use crate::sorting::SortingData;
use crate::strip::BottomStrip;
use crate::table::{self, TableEvent, TableView};
use crate::templates::TemplateGrid;
use crate::{SynapseEvent, state};

pub use dspk_electrophysiology::curation::views::{FEATURE_GRID_CHANNELS, PlotSettings, SPIKES_PER_UNIT, ViewKind};
use dspk_electrophysiology::curation::views::{Views, ViewsRequest};

mod actions;
mod keys;
mod panel;
mod render;
#[cfg(test)]
mod tests;

pub use keys::{CURATION_KEYS, curation_keys};
use keys::{curation_command, keys_help};
pub use panel::CurationPanel;

/// Plot sizes (physical pixels; shown scaled to their panels).
#[cfg(test)]
const PLOT_W: u32 = 720;
#[cfg(test)]
const PLOT_H: u32 = 420;
/// Units listed by the similarity view.
const SIMILAR_MAX: usize = 20;
/// Table row height and the table's width in layouts (logical px).
const ROW_H: f32 = 24.;
const TABLE_W: f32 = 560.;
/// Width of the Similar units column beside the table.
const SIMILAR_W: f32 = 300.;

/// How a view is shown: its icon on the Curation side bar and its title (the views and what
/// they compute are dspk-synapse's).
pub trait ViewKindUi {
    fn icon(self) -> gpui_kit::assets::IconName;
    fn title(self) -> &'static str;
}

impl ViewKindUi for ViewKind {
    /// Its icon on the Curation side bar.
    fn icon(self) -> gpui_kit::assets::IconName {
        use gpui_kit::assets::IconName as I;
        match self {
            Self::Table => I::Table,
            Self::Waveforms => I::AudioWaveform,
            Self::Features => I::ChartScatter,
            Self::Acg => I::ChartNoAxesColumn,
            Self::Isi => I::ChartColumn,
            Self::Amplitude => I::ChartLine,
            Self::Template => I::ChartSpline,
            Self::Similarity => I::Merge,
            Self::Correlograms => I::Grid2x2,
            Self::Templates => I::LayoutGrid,
            Self::Probe => I::MapPin,
            Self::FeatureGrid => I::Grid3x3,
            Self::TemplateFeatures => I::Blend,
            Self::FiringRate => I::ChartArea,
            Self::AmplitudeHist => I::ChartBar,
            Self::UnitScatter => I::ChartNoAxesCombined,
        }
    }

    fn title(self) -> &'static str {
        match self {
            Self::Table => "Units",
            Self::Waveforms => "Waveforms",
            Self::Features => "Features (PC1 · PC2; lasso, then Split)",
            Self::Acg => "Autocorrelogram",
            Self::Isi => "ISI",
            Self::Amplitude => "Amplitude over time (lasso, then Split)",
            Self::Template => "Template",
            Self::Similarity => "Similar units",
            Self::Correlograms => "Correlograms",
            Self::Templates => "All templates",
            Self::Probe => "Probe",
            Self::FeatureGrid => "Feature grid (PCs, best channels)",
            Self::TemplateFeatures => "Template features (two units)",
            Self::FiringRate => "Firing rate",
            Self::AmplitudeHist => "Amplitude histogram",
            Self::UnitScatter => "Units by depth (click: select)",
        }
    }
}

/// How the views are arranged.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Grid {
    /// Columns = √(plots).
    Auto,
    Columns(usize),
}

#[derive(Default, Clone)]
struct Plots {
    charts: HashMap<ViewKind, Arc<ChartGrid>>,
    note: String,
    /// The unit scatter's points (amplitude, depth) and their units: a click picks the nearest.
    scatter: Vec<(f32, f32, usize)>,
    /// How the features view projected its spikes (a lasso on it selects by the same).
    features: Option<dspk_electrophysiology::curation::views::FeatureBasis>,
}

pub struct CurationWorkspace {
    store: Entity<Store>,
    dock: Entity<DockArea>,
    strip: Entity<BottomStrip>,
    templates: Entity<TemplateGrid>,
    focus: FocusHandle,
    panels: HashMap<ViewKind, Entity<CurationPanel>>,
    /// Set while the dock is rebuilt: the panels it takes out are not being closed by the user.
    relayout: std::rc::Rc<std::cell::Cell<bool>>,
    /// Views shown, in layout order.
    visible: Vec<ViewKind>,
    grid: Grid,
    /// Units selected in the table (indices), the first one leads (its channel, its spikes).
    selected: Vec<usize>,
    /// The unit table, the sorting it shows, and the unit of each of its rows.
    table: Entity<TableView>,
    tabled: Option<*const SortingData>,
    rows: Vec<usize>,
    plots: Plots,
    computing: bool,
    /// Bumped by every new selection: older work sees it and stops.
    generation: Arc<AtomicU64>,
    /// The keyboard help shows.
    show_keys: bool,
    /// Optional explicit recording source selected in Curation's toolbar (`None` = active view's source).
    source_override: Option<String>,
    /// When `true`, extract waveforms/features from the raw stored source rather than Explore's processed chain.
    use_raw_signal: bool,
    /// A lasso drawn and not applied yet: on which view, for which lead unit (index), and the
    /// polygon in the chart's units. **Split** applies it.
    pending_split: Option<(ViewKind, usize, Vec<(f32, f32)>)>,
    pub settings: PlotSettings,
    _work: Option<Task<()>>,
    _subs: Vec<Subscription>,
}

impl CurationWorkspace {
    pub fn new(store: Entity<Store>, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let dock = cx.new(|cx| {
            let skin = DockSkin::new(cx);
            DockArea::new("curation", Some(1), window, cx).with_renderer(skin)
        });
        let strip =
            cx.new(|cx| BottomStrip::new(store.clone(), dspk_app_api::navigation::route::Workspace::Curation, cx));
        let relayout: std::rc::Rc<std::cell::Cell<bool>> = Default::default();
        let me = cx.weak_entity();
        let templates = cx.new(|_| {
            TemplateGrid::new(std::rc::Rc::new(move |u, add, _, cx| {
                let _ = me.update(cx, |w, cx| w.pick_unit(u, add, cx));
            }))
        });
        let table = cx.new(|_| {
            TableView::new("curation-units")
                .with_options(table::units_options())
                .with_colorizer(Arc::new(table::UnitColorizer))
        });
        let mut subs = vec![cx.subscribe(&store, |this, _, e: &AppEvent, cx| match e {
            AppEvent::Document(_) | AppEvent::RecordingChanged | AppEvent::PaletteChanged => {
                // The same sorting in other colours is drawn again
                this.tabled = None;
                this.selected.clear();
                this.plots = Plots::default();
                this.refresh(cx);
            }
            AppEvent::ExportPhy => {
                this.export_phy(cx);
            }
            _ => {}
        })];
        subs.push(cx.subscribe(&table, |this, _, e: &TableEvent, cx| {
            if let TableEvent::RowsSelected(rows) = e {
                this.rows_picked(rows, cx);
            }
        }));
        if let Some(st) = state(cx) {
            subs.push(cx.subscribe(&st, |this, _, e: &SynapseEvent, cx| match e {
                SynapseEvent::SortingLoaded(_) => {
                    this.selected.clear();
                    this.refresh(cx);
                }
                SynapseEvent::Curated(_) => {
                    // Merged-away units leave the selection
                    if let Some(s) = this.sorting(cx) {
                        this.selected.retain(|&u| s.units.get(u).is_some_and(|u| u.merged_into.is_none()));
                    }
                    this.refresh(cx);
                }
                SynapseEvent::UnitsChanged => {}
            }));
        }
        let visible = vec![
            ViewKind::Table,
            ViewKind::Waveforms,
            ViewKind::Features,
            ViewKind::Correlograms,
            ViewKind::Isi,
            ViewKind::Amplitude,
            ViewKind::Template,
            ViewKind::Similarity,
        ];
        let mut this = Self {
            store,
            dock,
            strip,
            templates,
            focus: cx.focus_handle(),
            panels: HashMap::new(),
            relayout,
            visible,
            grid: Grid::Auto,
            selected: Vec::new(),
            table,
            tabled: None,
            rows: Vec::new(),
            plots: Plots::default(),
            computing: false,
            generation: Arc::new(AtomicU64::new(0)),
            show_keys: false,
            source_override: None,
            use_raw_signal: false,
            pending_split: None,
            settings: PlotSettings::default(),
            _work: None,
            _subs: subs,
        };
        this.apply_layout(window, cx);
        this.refresh(cx);
        this
    }

    fn sorting(&self, cx: &App) -> Option<Arc<SortingData>> {
        state(cx)?.read(cx).active_sorting(cx)
    }

    /// Why the active sorting does not fit the open recording ([`SortingData::mismatch`]), if it
    /// does not: views that read the recording at its spikes say this instead of drawing.
    fn mismatch(&self, cx: &App) -> Option<String> {
        let sorting = self.sorting(cx)?;
        let sources = self.store.read(cx).sources()?.clone();
        let e = sources.default_entry();
        sorting.mismatch(e.channels, e.sample_rate.rate_hz())
    }

    /// The table of the loaded sorting (built once per sorting), its order, a default selection.
    fn refresh(&mut self, cx: &mut Context<Self>) {
        let Some(sorting) = self.sorting(cx) else {
            self.tabled = None;
            self.rows.clear();
            self.notify_panels(cx);
            return;
        };
        if self.tabled != Some(Arc::as_ptr(&sorting)) {
            // Newer values of the same sorting keep the sort and filter; the first starts with the
            // units with most spikes
            let first = self.rows.is_empty();
            let (data, rows) = table::units(&sorting);
            let palette = self.store.read(cx).palette();
            let rgb_colors: Vec<[u8; 3]> = rows
                .iter()
                .map(|&u| {
                    let c = palette.instance(u as u64);
                    [c.r, c.g, c.b]
                })
                .collect();
            let colors = rows.iter().map(|&u| Some(color(palette.instance(u as u64)).into())).collect();
            let provider = Arc::new(crate::thumbnails::UnitThumbnails::new(sorting.clone(), rows.clone(), rgb_colors));
            self.table.update(cx, |t, cx| {
                let thumb_state = t
                    .thumbnail_state()
                    .unwrap_or_else(|| table::ThumbnailState { enabled: true, ..Default::default() });
                t.update_data(data, cx);
                t.set_row_colors(colors, cx);
                t.set_thumbnails(Some(provider), thumb_state, cx);
                if first {
                    t.set_sort(Some((table::SPIKES, false)), cx);
                }
            });
            self.rows = rows;
            self.tabled = Some(Arc::as_ptr(&sorting));
        }
        if self.selected.is_empty() {
            self.selected.extend(self.rows.iter().copied().max_by_key(|&u| sorting.units[u].info.num_spikes));
        }
        self.notify_panels(cx);
        self.compute(cx);
    }

    /// Rows selected in the table: units already selected keep their place (the first leads).
    fn rows_picked(&mut self, rows: &[usize], cx: &mut Context<Self>) {
        let units: Vec<usize> = rows.iter().filter_map(|&r| self.rows.get(r).copied()).collect();
        self.selected.retain(|u| units.contains(u));
        let added: Vec<usize> = units.into_iter().filter(|u| !self.selected.contains(u)).collect();
        self.selected.extend(added);
        self.compute(cx);
    }

    /// The selection shown in the table.
    fn select_rows(&mut self, cx: &mut Context<Self>) {
        let rows: Vec<usize> = self.selected.iter().filter_map(|u| self.rows.iter().position(|r| r == u)).collect();
        self.table.update(cx, |t, cx| {
            let mut now = rows.clone();
            now.sort_unstable();
            // As it is already (a click in the table): its anchor stays
            if t.selected_rows() != now {
                t.set_selected_rows(rows, cx);
            }
        });
    }

    fn toggle_unit(&mut self, unit: usize, cx: &mut Context<Self>) {
        match self.selected.iter().position(|&u| u == unit) {
            Some(i) => {
                self.selected.remove(i);
            }
            None => self.selected.push(unit),
        }
        self.compute(cx);
    }

    /// The lead and `units` (Similar units' All; an empty list: the lead alone).
    fn select_with_lead(&mut self, units: &[usize], cx: &mut Context<Self>) {
        let Some(&lead) = self.selected.first() else { return };
        self.selected = std::iter::once(lead).chain(units.iter().copied().filter(|&u| u != lead)).collect();
        self.compute(cx);
    }

    /// Selects `unit` alone (a click without Ctrl / Shift, as in Phy).
    fn pick_unit(&mut self, unit: usize, add: bool, cx: &mut Context<Self>) {
        if add {
            self.toggle_unit(unit, cx);
        } else {
            self.selected = vec![unit];
            self.compute(cx);
        }
    }

    fn sorting_path(&self, cx: &App) -> Option<std::path::PathBuf> {
        state(cx)?.read(cx).active_sorting_path(cx)
    }

    fn set_source(&mut self, source: Option<String>, use_raw: bool, cx: &mut Context<Self>) {
        self.source_override = source.clone();
        self.use_raw_signal = use_raw;
        if let Some(src) = source {
            self.strip.update(cx, |s, cx| s.set_source(&src, cx));
        }
        self.compute(cx);
    }

    /// Resolves the signal, dataset, and source id Curation uses (respecting `source_override` and `use_raw_signal`).
    fn curation_signal(
        &self,
        cx: &App,
    ) -> Option<(Arc<dyn dspk::view::SignalBackend>, Arc<dspk_app_api::data::recording::Dataset>, String, bool)> {
        let store = self.store.read(cx);
        let sources = store.sources()?;
        let source = self
            .source_override
            .clone()
            .filter(|id| sources.entries().iter().any(|e| &e.id == id))
            .or_else(|| store.active_view().map(|v| store.view_source(v)))
            .unwrap_or_else(|| sources.default_entry().id.clone());
        let dataset = sources.get(&source);
        let processed_sig = (!self.use_raw_signal).then(|| store.signal_for(&source)).flatten();
        let is_processed = processed_sig.is_some();
        let signal = processed_sig.unwrap_or_else(|| dataset.signal().clone());
        Some((signal, dataset, source, is_processed))
    }

    /// The next (`dir` 1) or previous (−1) unit of the table's order, alone.
    fn step_unit(&mut self, dir: i64, cx: &mut Context<Self>) {
        let shown = self.table.read(cx).shown_rows();
        let order: Vec<usize> = shown.into_iter().filter_map(|r| self.rows.get(r).copied()).collect();
        if order.is_empty() {
            return;
        }
        let at = self.selected.first().and_then(|u| order.iter().position(|o| o == u));
        let next = match at {
            Some(i) => (i as i64 + dir).clamp(0, order.len() as i64 - 1) as usize,
            None => 0,
        };
        self.selected = vec![order[next]];
        self.compute(cx);
    }

    /// The lead unit with the next (or previous) unit most like it, for a merge decision
    /// (Phy's space / shift+space).
    fn step_similar(&mut self, dir: i64, cx: &mut Context<Self>) {
        let (Some(sorting), Some(&lead)) = (self.sorting(cx), self.selected.first()) else { return };
        let list = similar(&sorting, lead, SIMILAR_MAX);
        if list.is_empty() {
            return;
        }
        let at = self.selected.get(1).and_then(|u| list.iter().position(|(o, _)| o == u));
        let next = match at {
            Some(i) => (i as i64 + dir).clamp(0, list.len() as i64 - 1) as usize,
            None => 0,
        };
        self.selected = vec![lead, list[next].0];
        self.compute(cx);
    }
}
