//! The Sorting workspace (Plexon Offline Sorter style): run the installed sorters on the active
//! view, or on a part of it, and look at what they found, channel by channel.
//!
//! - Left, the control grid: the sorter (the ones the sorter programs' `describe` lists), the part
//!   of the recording (start, duration: a short run first), the probe, and every parameter of
//!   the sorter with its default shown (typed values replace it); Run.
//! - Centre: the view's runs (each sort made here; click one to show it, everywhere), the units
//!   of the selected channel as cards (waveform mean ± sd, ISI, spikes) and their clusters
//!   (PC1 · PC2 of the channel's spikes, unsorted grey).
//! - Right: the channels that have units, with their units and spikes; click one.
//! - Bottom: the strip (the channel's traces or a raster over the shared timeline).
//!
//! Judging and editing units (labels, merges) is the Curation workspace's.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;

use dspk_app_api::data::jobs::processed_path;
use dspk_app_api::data::remote;
use dspk_app_api::data::store::{AppEvent, Store, file_label};
use dspk_app_api::navigation::route::Workspace;
use dspk_app_api::platform::remote as remote_page;
use dspk_app_api::screens::explore::trace::trace_panel::color;
use dspk_app_api::ui::widgets::{EmptyState, MenuSelect, Section, row};
use dspk_electrophysiology::curation::channel::{ChannelCall, ChannelRequest, ChannelUnits, UnitWave, channel_units};
use dspk_electrophysiology::curation::service;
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

use crate::sort::{self, Described, PROBES, Param, SortRequest};
use crate::sorting::{SortingData, compute_isi_histogram, write_start_sec};
use crate::strip::{BottomStrip, view_signal};
use crate::table::{self, TableEvent, TableView};
use crate::templates::TemplateGrid;
use crate::{ID, SynapseEvent, plots, plugin_data, runs_of, sorting_of, state};
use dspk_app_api::ui::panel_edge::{PanelResize, RAIL_W, Side, follow_panel_drag, panel_edge, rail, toggle_item};
use dspk_app_api::ui::theme::palette::Palette;
use dspk_app_api::ui::theme::{PANE_GAP, RADIUS_LG};

mod render;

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
    inputs: Vec<(Param, Entity<InputState>)>,
    inputs_for: String,
    start: Entity<InputState>,
    duration: Entity<InputState>,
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
    grid: Entity<TemplateGrid>,
    /// The templates picked in the grid (the first leads).
    focused: Vec<usize>,
    /// The run compared with the shown one, and the matches found (unit of the shown run, unit
    /// of the other, agreement).
    compare_with: Option<PathBuf>,
    matches: Option<(PathBuf, PathBuf, Vec<(usize, usize, f32)>)>,
    _compare: Option<Task<()>>,
    _describe: Option<Task<()>>,
    /// Installing the sorters program, and the task doing it.
    installing: bool,
    _install: Option<Task<()>>,
    _work: Option<Task<()>>,
    _subs: Vec<Subscription>,
}

/// Pictures of a channel: each unit's card, and the clusters.
type ChannelPictures = (Vec<(usize, Arc<RenderImage>)>, Option<Arc<RenderImage>>);

/// Draws a channel's cards and clusters (on a background thread).
fn draw_channel(sorting: &SortingData, found: &ChannelUnits, palette: &Palette) -> ChannelPictures {
    let card = |w: &UnitWave| {
        let isi = compute_isi_histogram(&sorting.unit_times(w.unit), sorting.sample_rate, ISI_MAX_MS, ISI_BIN_MS);
        let refractory = (REFRACTORY_MS / ISI_BIN_MS) as f32;
        let colour = palette.instance(w.unit as u64);
        let frame = plots::unit_card(&w.mean, &w.sd, &isi, refractory, colour, palette, CARD_PX.0, CARD_PX.1, 1.5);
        plots::to_image(frame).map(|i| (w.unit, i))
    };
    let cards = found.waves.iter().filter(|w| w.unit < sorting.units.len()).filter_map(card).collect();
    let (w, h) = CLUSTER_PX;
    (cards, plots::to_image(plots::scatter(&found.points, &found.labels, palette, w, h, 1.5)))
}

impl SortingWorkspace {
    pub fn new(store: Entity<Store>, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let strip =
            cx.new(|cx| BottomStrip::new(store.clone(), dspk_app_api::navigation::route::Workspace::Sorting, cx));
        let me = cx.weak_entity();
        let grid = cx.new(|_| {
            TemplateGrid::new(std::rc::Rc::new(move |u, add, _, cx| {
                let _ = me.update(cx, |w, cx| w.focus_unit(u, add, cx));
            }))
        });
        let start = cx.new(|cx| InputState::new(window, cx).default_value("0"));
        let duration = cx.new(|cx| {
            InputState::new(window, cx).default_value(format!("{DEFAULT_DURATION_SEC}")).placeholder("to the end")
        });
        let table = cx.new(|cx| {
            let mut t = TableView::new("sorting-channels").with_options(table::channels_options());
            t.set_spec(table::channels_spec(), cx);
            t
        });
        let mut subs = vec![cx.subscribe(&store, |this, _, e: &AppEvent, cx| match e {
            AppEvent::Document(_) | AppEvent::RecordingChanged => this.refresh(cx),
            AppEvent::JobChanged => cx.notify(),
            _ => {}
        })];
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
            }));
        }
        let mut this = Self {
            store,
            strip,
            described: None,
            sorter: 0,
            inputs: Vec::new(),
            inputs_for: String::new(),
            start,
            duration,
            table,
            rows: Vec::new(),
            channel: None,
            cards: Vec::new(),
            clusters: None,
            computing: false,
            shown: None,
            tab: CenterTab::Channel,
            grid,
            focused: Vec::new(),
            run_error: None,
            rerun_ask: None,
            rerun: false,
            compare_with: None,
            matches: None,
            _compare: None,
            _describe: None,
            installing: false,
            _install: None,
            _work: None,
            _subs: subs,
        };
        this.describe(cx);
        this.refresh(cx);
        this
    }

    /// Asks the installed program what it can run (in the background).
    /// Installs the sorter programs (in the background), then asks them what they run.
    fn install_sorters(&mut self, cx: &mut Context<Self>) {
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

    fn describe(&mut self, cx: &mut Context<Self>) {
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

    fn sorting(&self, cx: &App) -> Option<Arc<SortingData>> {
        state(cx)?.read(cx).active_sorting(cx)
    }

    /// Inputs for the chosen sorter's parameters (rebuilt when it changes).
    fn sync_inputs(&mut self, window: &mut Window, cx: &mut Context<Self>) {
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

    /// The channels of the sorting shown, each marked in its largest unit's colour.
    fn refresh_table(&mut self, cx: &mut Context<Self>) {
        let Some(sorting) = self.sorting(cx) else {
            self.rows.clear();
            return;
        };
        let (data, rows) = table::channels(&sorting);
        let palette = self.store.read(cx).palette();
        let colors = rows.iter().map(|&(_, u)| Some(color(palette.instance(u as u64)).into())).collect();
        self.table.update(cx, |t, cx| {
            t.update_data(data, cx);
            t.set_row_colors(colors, cx);
        });
        self.rows = rows;
        self.select_row(cx);
    }

    /// The channel shown, selected in the table.
    fn select_row(&mut self, cx: &mut Context<Self>) {
        let row = self.rows.iter().position(|(c, _)| Some(*c) == self.channel);
        self.table.update(cx, |t, cx| t.set_selected_rows(row, cx));
    }

    /// Compares the shown run with `other` (loaded first when needed), in the background.
    fn compare_with(&mut self, other: PathBuf, cx: &mut Context<Self>) {
        self.compare_with = Some(other.clone());
        self.update_compare(cx);
    }

    fn update_compare(&mut self, cx: &mut Context<Self>) {
        let (Some(other), Some(st)) = (self.compare_with.clone(), state(cx)) else { return };
        let Some(shown) = self.store.read(cx).active_view().and_then(sorting_of) else { return };
        if self.matches.as_ref().is_some_and(|(a, b, _)| *a == shown && *b == other) {
            return;
        }
        let (a, b) = (st.read(cx).sorting(&shown), st.read(cx).sorting(&other));
        let (Some(a), Some(b)) = (a, b) else {
            // Loaded first; the comparison follows (SortingLoaded refreshes)
            st.update(cx, |s, cx| {
                s.load(shown.clone(), cx);
                s.load(other.clone(), cx);
            });
            return;
        };
        let work =
            cx.background_spawn(async move { crate::sorting::compare(&a, &b, crate::sorting::MATCH_TOLERANCE_MS) });
        self._compare = Some(cx.spawn(async move |this, cx| {
            let m = work.await;
            let _ = this.update(cx, |w, cx| {
                w.matches = Some((shown, other, m));
                cx.notify();
            });
        }));
    }

    /// The comparison of the shown run with another: each unit's best match and its agreement.
    fn compare_view(&self, sorting: &SortingData, cx: &mut Context<Self>) -> AnyElement {
        let t = cx.theme();
        let (muted, border) = (t.muted_foreground, t.border);
        let view = self.store.read(cx).active_view().cloned();
        let shown = view.as_ref().and_then(sorting_of);
        let runs: Vec<PathBuf> =
            view.as_ref().map(runs_of).unwrap_or_default().into_iter().filter(|r| Some(r) != shown.as_ref()).collect();
        let names: Vec<SharedString> = runs
            .iter()
            .map(|p| SharedString::from(file_label(p).trim_end_matches(".sorting.zarr").to_string()))
            .collect();
        let current = self.compare_with.as_ref().and_then(|c| runs.iter().position(|r| r == c));
        let me = cx.entity().downgrade();
        let runs2 = runs.clone();
        let pick = MenuSelect::new("compare-with", names, current, move |i, _, cx| {
            let _ = me.update(cx, |w, cx| w.compare_with(runs2[i].clone(), cx));
        });
        let other = self.compare_with.as_ref().and_then(|p| state(cx).and_then(|s| s.read(cx).sorting(p)));
        let palette = self.store.read(cx).palette();
        let summary = |s: &SortingData| {
            let mut labels: BTreeMap<String, usize> = BTreeMap::new();
            for u in s.alive() {
                *labels.entry(s.units[u].info.quality_label.clone()).or_default() += 1;
            }
            let l = labels.iter().map(|(k, v)| format!("{v} {k}")).collect::<Vec<_>>().join(" · ");
            format!("{} · {} units · {} spikes · {l}", s.sorter, s.alive().count(), s.times.len())
        };
        let rows = self
            .matches
            .as_ref()
            .filter(|(a, b, _)| Some(a) == shown.as_ref() && Some(b) == self.compare_with.as_ref())
            .map(|(_, _, m)| m.clone())
            .unwrap_or_default();
        let agreeing = rows.iter().filter(|r| r.2 >= 0.8).count();
        v_flex()
            .id("sorting-compare")
            .flex_1()
            .min_h_0()
            .overflow_y_scroll()
            .p_3()
            .gap_3()
            .child(
                h_flex()
                    .gap_2()
                    .child(div().text_sm().font_weight(FontWeight::SEMIBOLD).child("Compare with"))
                    .child(pick),
            )
            .when(runs.is_empty(), |d| {
                d.child(div().text_xs().text_color(muted).child(
                    "Run another sorter (or the same with other settings): every run of this view can be compared.",
                ))
            })
            .child(div().text_xs().child(format!("Shown: {}", summary(sorting))))
            .children(other.as_ref().map(|o| div().text_xs().child(format!("Other: {}", summary(o)))))
            .when(!rows.is_empty(), |d| {
                d.child(div().text_xs().text_color(muted).child(format!(
                    "{agreeing} of {} units found in both (agreement ≥ 0.8; spikes within {} ms count as the same)",
                    rows.len(),
                    crate::sorting::MATCH_TOLERANCE_MS
                )))
            })
            .child(v_flex().children(rows.iter().take(200).map(|&(u, v, sc)| {
                let other_id = other.as_ref().map_or_else(
                    || "?".to_string(),
                    |o| o.units.get(v).map_or("?".into(), |x| x.info.unit_id.to_string()),
                );
                h_flex()
                    .h(px(22.))
                    .gap_3()
                    .border_b_1()
                    .border_color(border)
                    .child(div().size(px(8.)).rounded_full().bg(color(palette.instance(u as u64))))
                    .child(div().w(px(80.)).text_xs().child(format!("Unit {}", sorting.units[u].info.unit_id)))
                    .child(div().w(px(80.)).text_xs().child(format!("↔ unit {other_id}")))
                    .child(div().w(px(50.)).text_xs().font_weight(FontWeight::SEMIBOLD).child(format!("{sc:.2}")))
                    .child(div().h(px(4.)).w(px(120. * sc)).rounded_sm().bg(color(palette.instance(u as u64))))
                    .child(
                        div().text_xs().text_color(muted).child(format!("{} spikes", sorting.units[u].info.num_spikes)),
                    )
            })))
            .into_any_element()
    }

    fn set_tab(&mut self, tab: CenterTab, cx: &mut Context<Self>) {
        self.tab = tab;
        self.sync_grid(cx);
        cx.notify();
    }

    fn sync_grid(&mut self, cx: &mut Context<Self>) {
        let sorting = self.sorting(cx);
        let palette = self.store.read(cx).palette();
        let selected = self.focused.clone();
        self.grid.update(cx, |g, cx| g.set(sorting, selected, palette, cx));
    }

    /// Templates picked in the grid (Ctrl / Shift+click adds or removes one): the lead's channel,
    /// and every picked unit's spikes on the timeline (the window jumps to the lead's next spike).
    fn focus_unit(&mut self, unit: usize, add: bool, cx: &mut Context<Self>) {
        let Some(sorting) = self.sorting(cx) else { return };
        if add {
            match self.focused.iter().position(|&u| u == unit) {
                Some(i) => {
                    self.focused.remove(i);
                }
                None => self.focused.push(unit),
            }
        } else {
            self.focused = vec![unit];
        }
        let Some(&lead) = self.focused.first() else {
            self.sync_grid(cx);
            return;
        };
        self.channel = Some(sorting.units[lead].info.primary_channel);
        self.select_row(cx);
        self.compute(cx);
        let map = self
            .store
            .read(cx)
            .active_view()
            .and_then(|v| v.recording.channels.clone())
            .filter(|c| sorting.channels == Some(c.len()));
        let mut channels: Vec<usize> = Vec::new();
        for &u in &self.focused {
            for &c in &sorting.units[u].extent.channels {
                if let Some(v) = map.as_ref().map_or(Some(c), |m| m.get(c).copied()) {
                    if !channels.contains(&v) {
                        channels.push(v);
                    }
                }
            }
        }
        let units = self.focused.clone();
        self.strip.update(cx, |s, cx| {
            s.set_focus(units, channels, cx);
            if !add {
                s.step_spike(true, cx);
            }
        });
        self.sync_grid(cx);
    }

    fn pick_channel(&mut self, channel: usize, cx: &mut Context<Self>) {
        self.channel = Some(channel);
        self.compute(cx);
    }

    /// The units of the channel, largest first.
    fn channel_units(sorting: &SortingData, channel: usize) -> Vec<usize> {
        let mut units: Vec<usize> =
            sorting.alive().filter(|&u| sorting.units[u].info.primary_channel == channel).collect();
        units.sort_by_key(|&u| std::cmp::Reverse(sorting.units[u].info.num_spikes));
        units
    }

    /// The `channel` call for a sorting on the page's server; `None` when it is not served.
    fn served_call(&self, request: &ChannelRequest, cx: &App) -> Option<Vec<u8>> {
        let view = self.store.read(cx).active_view()?;
        let st = state(cx)?.read(cx);
        let path = st.active_sorting_path(cx).filter(|p| st.served.contains(p))?;
        let call = ChannelCall {
            path: path.to_string_lossy().into_owned(),
            ops: st.curations.get(&path).map(|l| l.ops.clone()).unwrap_or_default(),
            request: request.clone(),
            processing: view
                .ops
                .iter()
                .filter(|o| o.enabled)
                .filter_map(|o| serde_json::to_string(&o.node).ok())
                .collect(),
        };
        serde_json::to_vec(&call).ok()
    }

    /// Cards and clusters of the channel's units, on a background thread.
    fn compute(&mut self, cx: &mut Context<Self>) {
        let (Some(sorting), Some(channel)) = (self.sorting(cx), self.channel) else {
            self.cards.clear();
            self.clusters = None;
            return;
        };
        let s = self.store.read(cx);
        let Some((signal, _, _)) = view_signal(s) else { return };
        // A subset view sorted on its own output: the sorting's channel i is the view's i-th
        let map =
            s.active_view().and_then(|v| v.recording.channels.clone()).filter(|c| sorting.channels == Some(c.len()));
        let to_view = move |c: usize| map.as_ref().map_or(Some(c), |m| m.get(c).copied());
        let Some(view_channel) = to_view(channel) else { return };
        let mut units = Self::channel_units(&sorting, channel);
        units.truncate(MAX_CARDS);
        let palette = s.palette();
        let lead_channels: Vec<usize> = units
            .first()
            .map(|&u| sorting.units[u].extent.channels.iter().filter_map(|&c| to_view(c)).collect())
            .unwrap_or_else(|| vec![view_channel]);
        let strip_units = units.clone();
        // Templates picked in the grid keep the strip on them
        if self.focused.is_empty() {
            self.strip.update(cx, |st, cx| st.set_focus(strip_units, lead_channels, cx));
        }
        self.computing = true;
        let request = ChannelRequest { units, channel: view_channel, spikes_per_unit: SPIKES_PER_UNIT };
        // The signal's numbers: from the server for a sorting it serves (with this page's edits, so
        // units are numbered alike) rather than its windows sent here; else read here
        let found: Task<Result<ChannelUnits, String>> = match self.served_call(&request, cx) {
            Some(body) => cx.spawn(async move |_, _| {
                let reply = remote_page::plugin_call(service::PLUGIN, "channel", body).await;
                let reply = reply.map_err(|e| format!("{e:#}"))?;
                serde_json::from_slice(&reply).map_err(|e| e.to_string())
            }),
            None => cx.background_spawn({
                let sorting = sorting.clone();
                async move { Ok(channel_units(&sorting, &crate::sorting::windows_of(&signal, &sorting), &request)) }
            }),
        };
        let background = cx.background_executor().clone();
        let work = cx.spawn(async move |_, _| {
            let found = found.await?;
            Ok::<_, String>(background.spawn(async move { draw_channel(&sorting, &found, &palette) }).await)
        });
        self._work = Some(cx.spawn(async move |this, cx| {
            let drawn = work.await;
            let _ = this.update(cx, |w, cx| {
                match drawn {
                    Ok((cards, clusters)) => {
                        w.cards = cards;
                        w.clusters = clusters;
                    }
                    Err(e) => {
                        w.cards.clear();
                        w.clusters = None;
                        w.store.update(cx, |s, cx| s.set_status(format!("The channel's units: {e}"), cx));
                    }
                }
                w.computing = false;
                cx.notify();
            });
        }));
    }

    /// `Some(seconds)` from an input; empty: `None`.
    fn seconds(input: &Entity<InputState>, cx: &App) -> Result<Option<f64>, String> {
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
    fn use_visible_window(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let (start, win) = {
            let tl = &self.store.read(cx).timeline;
            let origin = view_signal(self.store.read(cx)).map_or(0.0, |v| v.1.start_time_sec);
            ((tl.window_start_sec - origin).max(0.0), tl.visible_window_sec)
        };
        self.start.update(cx, |i, cx| i.set_value(format!("{start:.3}"), window, cx));
        self.duration.update(cx, |i, cx| i.set_value(format!("{win:.3}"), window, cx));
    }

    /// Runs the chosen sorter on the active view over the part asked for; the result is linked
    /// to the view and added to its runs.
    fn run(&mut self, cx: &mut Context<Self>) {
        // A refusal is shown under the Run button (and in the status bar)
        let status = |w: &mut Self, text: String, cx: &mut Context<Self>| {
            w.run_error = Some(text.clone());
            w.store.update(cx, |s, cx| s.set_status(text, cx));
            cx.notify();
        };
        self.run_error = None;
        let Some(Ok(d)) = &self.described else { return };
        let Some((sorter, raw_input)) = d.sorters.get(self.sorter).map(|s| (s.name.clone(), s.raw_input)) else {
            return;
        };
        let Some(view) = self.store.read(cx).active_view().cloned() else { return };
        let (start, duration) = match (Self::seconds(&self.start, cx), Self::seconds(&self.duration, cx)) {
            (Ok(s), Ok(d)) => (s.filter(|s| *s > 0.0), d),
            (Err(e), _) | (_, Err(e)) => return status(self, e, cx),
        };
        let params: Vec<(String, String)> = self
            .inputs
            .iter()
            .filter_map(|(p, input)| {
                let v = input.read(cx).value().trim().to_string();
                (!v.is_empty() && v != p.default).then(|| (p.flag.clone(), v))
            })
            .collect();
        // A sorter that preprocesses itself reads the recording as stored, never the view's output
        // (filtering twice); the others read what the view's processing writes
        let processed = !raw_input && view.ops.iter().any(|o| o.enabled);
        let probe = state(cx).map_or(0, |s| s.read(cx).probe);
        let part = match (start, duration) {
            (None, None) => "the whole recording".to_string(),
            (s, d) => format!(
                "{} s{}",
                s.unwrap_or(0.0),
                d.map(|d| format!(" + {d} s")).unwrap_or_else(|| " to the end".into())
            ),
        };
        // The same sorter over the same part already: ask before running it again (the new run is
        // kept beside it, named with the time it starts)
        let base = match remote::parse_uri(&view.recording.path) {
            Some((_, remote_path)) => sort::run_path(std::path::Path::new(&remote_path), &sorter, start, duration),
            None => sort::run_path(&view.recording.path, &sorter, start, duration),
        };
        if !std::mem::take(&mut self.rerun) {
            #[cfg_attr(target_family = "wasm", allow(unused_mut))]
            let mut earlier: Vec<PathBuf> = runs_of(&view).into_iter().filter(|r| sort::same_run(&base, r)).collect();
            #[cfg(not(target_family = "wasm"))]
            if let Some(dir) = base.parent().filter(|d| d.is_dir()) {
                let on_disk: Vec<PathBuf> = std::fs::read_dir(dir)
                    .into_iter()
                    .flatten()
                    .flatten()
                    .map(|e| e.path())
                    .filter(|p| sort::same_run(&base, p) && !earlier.contains(p))
                    .collect();
                earlier.extend(on_disk);
            }
            if let Some(last) = earlier.into_iter().max_by_key(|p| sort::run_time(&base, p).is_some()) {
                let when = sort::run_time(&base, &last);
                self.rerun_ask = Some((last, when));
                cx.notify();
                return;
            }
        }
        self.rerun_ask = None;
        let started = dspk_synapse::curation::unix_now();
        let id = view.id.clone();
        // The result: its part's start recorded, then linked to the view (Explore, Curation follow)
        let done = move |s: &mut Store, path: PathBuf, cx: &mut Context<Store>| {
            if let Some(t) = start {
                if let Err(e) = write_start_sec(&path, t) {
                    s.set_status(format!("{}: {e}", dspk_session::paths::short_path(&path)), cx);
                }
            }
            let Some(v) = s.doc.view(&id).cloned() else { return };
            let data = plugin_data(&v, Some(&path), Some(&path));
            let _ = s.execute(SessionCommand::SetPluginData { view: id.clone(), plugin: ID.into(), data }, cx);
        };

        // A recording on a server (dspk://): sorted there, the sorting fetched here
        if let Some((server, remote_path)) = remote::parse_uri(&view.recording.path) {
            if processed {
                return status(
                    self,
                    format!(
                        "{} has processing ops: on a server, sort the recording itself (turn its ops off); processing there comes later",
                        view.name
                    ),
                    cx,
                );
            }
            let Some(profile) = remote::profile_named(&server) else {
                return status(self, format!("No server named {server:?} in Settings"), cx);
            };
            // Named after the part, as local runs are, so runs of different parts do not collide
            let output =
                sort::stamped(&sort::run_path(std::path::Path::new(&remote_path), &sorter, start, duration), started)
                    .to_string_lossy()
                    .into_owned();
            let job = remote::wire::Configure {
                sorter: sorter.clone(),
                recording: remote_path,
                output,
                params: params.iter().map(|(flag, v)| (flag.trim_start_matches('-').to_string(), v.clone())).collect(),
                source: String::new(),
                probe: PROBES[probe].0.unwrap_or_default().to_string(),
                start_sec: start.unwrap_or(0.0),
                duration_sec: duration.unwrap_or(0.0),
            };
            let results = self.store.read(cx).session.results_dir();
            let label = format!("{sorter} on {} ({part}) on {}", view.name, profile.name);
            let node = view.id.clone();
            self.store.update(cx, |s, cx| {
                s.start_job_on(
                    [node],
                    label,
                    move |send| remote::remote_sort(profile, job, results, move |m| send(m)),
                    done,
                    cx,
                )
            });
            return;
        }

        let (recording, source) = if processed {
            let written = processed_path(&view.recording.path, &view.id);
            if !written.exists() {
                return status(
                    self,
                    format!(
                        "Write the processed recording of {} first (Pipeline or Explore → Processing → Write): sorters read files",
                        view.name
                    ),
                    cx,
                );
            }
            (written, None)
        } else {
            (view.recording.path.clone(), view.recording.source.clone())
        };
        let output = sort::stamped(&sort::run_path(&recording, &sorter, start, duration), started);
        let req = SortRequest {
            sorter: sorter.clone(),
            recording,
            source,
            probe: PROBES[probe].0.map(str::to_string),
            output,
            params,
            start_sec: start,
            duration_sec: duration,
        };
        let node = view.id.clone();
        self.store.update(cx, |s, cx| {
            s.start_job_on(
                [node],
                format!("{sorter} on {} ({part})", view.name),
                move |send| sort::sort(&req, move |m| send(m)),
                done,
                cx,
            )
        });
    }

    /// Shows run `path` (links it to the view; Explore, Curation and this follow).
    fn show_run(&mut self, path: PathBuf, cx: &mut Context<Self>) {
        let Some(view) = self.store.read(cx).active_view().cloned() else { return };
        let data = plugin_data(&view, Some(&path), None);
        let _ = self.store.update(cx, |s, cx| {
            s.execute(SessionCommand::SetPluginData { view: view.id.clone(), plugin: ID.into(), data }, cx)
        });
    }
}
