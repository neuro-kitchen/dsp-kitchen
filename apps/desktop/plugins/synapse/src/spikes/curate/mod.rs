//! The Curation workspace (Phy style): the active view's sorting in views the user arranges, its
//! units judged and edited. Every view is a dock panel (drag a tab to snap it beside, under or
//! into another; close it), the Views menu toggles each one, the Layout menu applies a grid.
//! Views: the unit table (kitchen-table: sort by any column, filter by label), the selected
//! units' waveforms, their features (PC1 vs PC2), autocorrelogram, ISI, amplitude over time, the
//! lead unit's template, and the units most similar to it (template similarity: merge
//! candidates). Under them the bottom strip: the lead unit's channels over the shared timeline
//! (or a raster), previous / next spike.
//!
//! The curation is a document of the project's core: an edit made by somebody else (a page, an agent)
//! shows here as one's own does, and one whose unit was merged is followed into the new unit.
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
use kitchen_ui::widgets::key_chip;

use crate::curation::{LABELS, similar};
use crate::sorting::SortingData;
use crate::strip::BottomStrip;
use crate::table::{self, TableEvent, TableView};
use crate::templates::TemplateGrid;
use crate::{SynapseEvent, state};
use dspk_electrophysiology::curation::charts::ChartGrid;
use dspk_electrophysiology::curation::document::CurationEdit;

pub use dspk_electrophysiology::curation::views::{FEATURE_GRID_CHANNELS, PlotSettings, SPIKES_PER_UNIT, ViewKind};
use dspk_electrophysiology::curation::views::{Views, ViewsRequest};

mod compute;
mod edits;
mod keys;
mod layout;
mod panel;
mod render;
mod selection;
#[cfg(not(target_family = "wasm"))]
pub(crate) mod shared;
mod source;
mod split;
#[cfg(test)]
mod tests;

pub use keys::{CURATION_KEYS, curation_keys};
use keys::{key_of, keys_help};
pub use panel::CurationPanel;
use selection::ids_of;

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
    /// The same by unit id, as last computed: an edit elsewhere may number the units otherwise.
    selected_ids: Vec<usize>,
    /// Units (ids) an edit made, to select once the sorting shown has them.
    to_select: Option<Vec<usize>>,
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
    /// What the side panels select.
    #[cfg(not(target_family = "wasm"))]
    _shared: Option<Task<()>>,
    _subs: Vec<Subscription>,
}

impl CurationWorkspace {
    pub fn new(store: Entity<Store>, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let dock = cx.new(|cx| {
            let skin = DockSkin::new(cx);
            DockArea::new("curation", Some(1), window, cx).with_renderer(skin)
        });
        let strip = cx.new(|cx| BottomStrip::new(store.clone(), crate::spikes::Mode::Curate, cx));
        let relayout: std::rc::Rc<std::cell::Cell<bool>> = Default::default();
        let me = cx.weak_entity();
        let templates = cx.new(|_| {
            TemplateGrid::new(std::rc::Rc::new(move |u, add, _, cx| {
                let _ = me.update(cx, |w, cx| w.pick_unit(u, add, cx));
            }))
        });
        let table = cx.new(|cx| {
            let mut t = TableView::new("curation-units")
                .with_options(table::units_options())
                .with_colorizer(Arc::new(table::UnitColorizer));
            t.set_spec(table::units_spec(), cx);
            t
        });
        let mut subs = vec![cx.subscribe(&store, |this, _, e: &AppEvent, cx| match e {
            AppEvent::Document(_) | AppEvent::RecordingChanged | AppEvent::PaletteChanged => {
                // The same sorting in other colours is drawn again
                this.tabled = None;
                this.clear_selection();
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
                    this.clear_selection();
                    this.refresh(cx);
                }
                SynapseEvent::Curated(path) => {
                    if this.sorting_path(cx).as_ref() != Some(path) {
                        return;
                    }
                    this.follow_edits(cx);
                    // A save changes the toolbar alone
                    if this.sorting(cx).map(|s| Arc::as_ptr(&s)) == this.tabled {
                        cx.notify();
                    } else {
                        this.refresh(cx);
                    }
                }
                SynapseEvent::RunsChanged | SynapseEvent::ModeChanged | SynapseEvent::SortersChanged => {}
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
        #[cfg(not(target_family = "wasm"))]
        let shared = shared::follow(&dspk_app_api::panels::values(cx), cx);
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
            selected_ids: Vec::new(),
            to_select: None,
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
            #[cfg(not(target_family = "wasm"))]
            _shared: shared,
            _subs: subs,
        };
        this.apply_layout(window, cx);
        this.refresh(cx);
        this
    }

    fn clear_selection(&mut self) {
        self.selected.clear();
        self.selected_ids.clear();
        self.to_select = None;
    }

    /// The table of the loaded sorting (built once per sorting), its order, a default selection.
    fn refresh(&mut self, cx: &mut Context<Self>) {
        let Some(sorting) = self.sorting(cx) else {
            self.tabled = None;
            self.rows.clear();
            // The ids were another sorting's
            #[cfg(not(target_family = "wasm"))]
            self.share_selection(cx);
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
}
