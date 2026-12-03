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
use crate::templates::TemplateGrid;
use crate::{ID, SynapseEvent, plots, plugin_data, runs_of, sorting_of, state};
use dspk_app_api::ui::panel_edge::{PanelResize, RAIL_W, Side, follow_panel_drag, panel_edge, rail, toggle_item};
use dspk_app_api::ui::theme::palette::Palette;
use dspk_app_api::ui::theme::{PANE_GAP, RADIUS_LG};

/// Widths of the side columns (logical px), card size (logical and rendered px).
const LEFT_W: f32 = 300.;
const RIGHT_W: f32 = 300.;
/// The channel table's width in the Channels tab.
const CHANNELS_W: f32 = 232.;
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
        let colour = palette.unit(w.unit);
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
        let mut subs = vec![cx.subscribe(&store, |this, _, e: &AppEvent, cx| match e {
            AppEvent::Document(_) | AppEvent::RecordingChanged => this.refresh(cx),
            AppEvent::JobChanged => cx.notify(),
            _ => {}
        })];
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
            self.compute(cx);
            self.sync_grid(cx);
        }
        cx.notify();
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
                    .child(div().size(px(8.)).rounded_full().bg(color(palette.unit(u))))
                    .child(div().w(px(80.)).text_xs().child(format!("Unit {}", sorting.units[u].info.unit_id)))
                    .child(div().w(px(80.)).text_xs().child(format!("↔ unit {other_id}")))
                    .child(div().w(px(50.)).text_xs().font_weight(FontWeight::SEMIBOLD).child(format!("{sc:.2}")))
                    .child(div().h(px(4.)).w(px(120. * sc)).rounded_sm().bg(color(palette.unit(u))))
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
        let Some(sorter) = d.sorters.get(self.sorter).map(|s| s.name.clone()) else { return };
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
        let processed = view.ops.iter().any(|o| o.enabled);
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

    // ------------------------------------------------------------------------
    // Columns
    // ------------------------------------------------------------------------

    /// The sorter's side (left: sorter, part, probe, Run, runs) and its parameters (right).
    fn control_grid(&mut self, window: &mut Window, cx: &mut Context<Self>) -> (AnyElement, AnyElement) {
        self.sync_inputs(window, cx);
        let t = cx.theme();
        let (muted, danger) = (t.muted_foreground, t.danger);
        let running = self.store.read(cx).job.as_ref().map(|j| (j.label.clone(), j.fraction, j.line.clone()));
        let me = cx.entity().downgrade();
        let sorter_section = match &self.described {
            None => Section::new("Sorter").child(div().text_xs().text_color(muted).child("Asking the sorter programs what they run…")),
            Some(Err(e)) => Section::new("Sorter")
                .child(div().text_xs().text_color(danger).child(e.clone()))
                // The desktop installs the program itself (a page sorts on its server)
                .when(dspk_app_api::platform::LOCAL_FILES, |d| {
                    let me = me.clone();
                    d.child(
                        Button::new("sorters-install")
                            .primary()
                            .icon(gpui_kit::component::IconName::ArrowDown)
                            .label(if self.installing { "Installing sorters…" } else { "Install sorters" })
                            .tooltip("Download the sorter programs for this computer from this version's release (each checked against its manifest)")
                            .disabled(self.installing)
                            .on_click(move |_, _, cx| {
                                let _ = me.update(cx, |w, cx| w.install_sorters(cx));
                            }),
                    )
                })
                .child({
                    let me = me.clone();
                    Button::new("sorters-retry").outline().label("Look again").on_click(move |_, _, cx| {
                        let _ = me.update(cx, |w, cx| w.describe(cx));
                    })
                }),
            Some(Ok(d)) => {
                let names: Vec<SharedString> = d.sorters.iter().map(|s| SharedString::from(s.name.clone())).collect();
                let pick = {
                    let me = me.clone();
                    MenuSelect::new("sorting-sorter", names, Some(self.sorter), move |i, _, cx| {
                        let _ = me.update(cx, |w, cx| {
                            w.sorter = i;
                            cx.notify();
                        });
                    })
                };
                let about = d.sorters.get(self.sorter).map(|s| s.about.clone()).unwrap_or_default();
                let recipes: Vec<String> = self.store.read(cx).doc.recipes.values().filter(|r| r.is_sorter()).map(|r| r.name.clone()).collect();
                Section::new("Sorter")
                    .child(pick)
                    .child(div().text_xs().text_color(muted).child(about))
                    .when(!recipes.is_empty(), |d| {
                        d.child(div().text_xs().text_color(muted).child(format!(
                            "Recipes labelled sorter: {}. They chain ops only: detection and clustering are not Pipeline nodes yet, so they cannot run here yet.",
                            recipes.join(", ")
                        )))
                    })
                    .child(div().text_xs().text_color(muted).truncate().child(format!(
                        "sorter programs {} · {}",
                        d.version,
                        d.programs.iter().map(|p| dspk_session::paths::short_path(p)).collect::<Vec<_>>().join(", ")
                    )))
            }
        };
        let probe = state(cx).map_or(0, |s| s.read(cx).probe);
        let probe_pick = MenuSelect::new(
            "sorting-probe",
            PROBES.iter().map(|(_, n)| SharedString::from(*n)).collect(),
            Some(probe),
            move |i, _, cx| {
                if let Some(st) = state(cx) {
                    st.update(cx, |s, cx| {
                        s.probe = i;
                        s.choices_changed(cx);
                    });
                }
            },
        );
        let part = Section::new("Part of the recording")
            .child(row("Start (s)", div().w_full().child(Input::new(&self.start).small())))
            .child(row("Duration (s)", div().w_full().child(Input::new(&self.duration).small())))
            .child({
                let me = me.clone();
                Button::new("sorting-visible-window").ghost().xsmall().label("Use the visible window").on_click(
                    move |_, window, cx| {
                        let _ = me.update(cx, |w, cx| w.use_visible_window(window, cx));
                    },
                )
            })
            .child(
                div()
                    .text_xs()
                    .text_color(muted)
                    .child("Sort a minute first to try settings; an empty duration sorts to the end."),
            )
            .child(row("Probe", probe_pick));
        // Each parameter: its name over a full-width input (its default as the placeholder), its
        // help under it; nothing wider than the panel
        let params = v_flex().gap_3().children(self.inputs.iter().map(|(p, input)| {
            v_flex()
                .gap_1()
                .child(div().text_sm().font_weight(FontWeight::SEMIBOLD).truncate().child(p.name.replace('_', " ")))
                .child(div().w_full().child(Input::new(input).small()))
                .when(!p.help.is_empty(), |d| {
                    d.child(div().text_xs().text_color(muted).line_clamp(3).child(p.help.clone()))
                })
        }));
        let run = match running {
            Some((label, fraction, line)) => v_flex()
                .gap_1()
                .child(div().text_xs().child(format!(
                    "{label}{}",
                    fraction.map(|f| format!(" · {:.0} %", f * 100.0)).unwrap_or_default()
                )))
                .child(div().text_xs().text_color(muted).truncate().child(line))
                .child({
                    let store = self.store.clone();
                    Button::new("sorting-cancel")
                        .outline()
                        .small()
                        .label("Cancel")
                        .on_click(move |_, _, cx| store.update(cx, |s, cx| s.cancel_job(cx)))
                })
                .into_any_element(),
            None => {
                let me = me.clone();
                let me_ask = me.clone();
                let ready = matches!(self.described, Some(Ok(_))) && self.store.read(cx).active_view().is_some();
                // Why the last run did not start, or how the last job failed
                let failed = self
                    .run_error
                    .clone()
                    .or_else(|| self.store.read(cx).last_failed.as_ref().map(|(label, e)| format!("{label}: {e}")));
                v_flex()
                    .gap_1()
                    .child(Button::new("sorting-run").primary().icon(Icon::new(IconName::Play)).label("Run").disabled(!ready).on_click(move |_, _, cx| {
                        let _ = me.update(cx, |w, cx| w.run(cx));
                    }))
                    .children(failed.filter(|_| self.rerun_ask.is_none()).map(|e| div().id("sorting-run-error").text_xs().text_color(danger).line_clamp(4).child(e)))
                    .children(self.rerun_ask.clone().map(|(earlier, when)| {
                        let (me2, me3) = (me_ask.clone(), me_ask.clone());
                        let sorter = self.described.as_ref().and_then(|d| d.as_ref().ok()).and_then(|d| d.sorters.get(self.sorter)).map(|s| s.name.clone()).unwrap_or_default();
                        let text = format!(
                            "{sorter} already sorted this part of the recording{}. Run it again? The new run is kept beside it.",
                            when.map(|w| format!(" ({w})")).unwrap_or_default()
                        );
                        v_flex()
                            .id("sorting-rerun-ask")
                            .gap_1()
                            .child(div().text_xs().child(text))
                            .child(
                                h_flex()
                                    .gap_1()
                                    .child(Button::new("sorting-rerun").small().outline().label("Run again").on_click(move |_, _, cx| {
                                        let _ = me2.update(cx, |w, cx| {
                                            w.rerun = true;
                                            w.run(cx);
                                        });
                                    }))
                                    .child(Button::new("sorting-open-earlier").small().ghost().label("Open that run").on_click(move |_, _, cx| {
                                        let p = earlier.clone();
                                        let _ = me3.update(cx, |w, cx| {
                                            w.rerun_ask = None;
                                            w.show_run(p, cx);
                                        });
                                    })),
                            )
                    }))
                    .into_any_element()
            }
        };
        let n = self.inputs.len();
        let left = v_flex()
            .id("sorting-controls")
            .size_full()
            .overflow_y_scroll()
            .p_3()
            .gap_4()
            .child(sorter_section)
            .child(part)
            .child(run)
            .child(self.runs(cx))
            .into_any_element();
        let right = v_flex()
            .id("sorting-parameters")
            .size_full()
            .overflow_y_scroll()
            .p_3()
            .gap_3()
            .child(
                div().text_xs().font_weight(FontWeight::SEMIBOLD).text_color(muted).child(format!("PARAMETERS · {n}")),
            )
            .child(
                div()
                    .text_xs()
                    .text_color(muted)
                    .child("Empty: the default (shown in grey). Typed values go to the sorter."),
            )
            .child(params)
            .into_any_element();
        (left, right)
    }

    fn runs(&self, cx: &mut Context<Self>) -> impl IntoElement + use<> {
        let t = cx.theme();
        let (muted, border, accent) = (t.muted_foreground, t.border, t.accent);
        let view = self.store.read(cx).active_view().cloned();
        let runs = view.as_ref().map(runs_of).unwrap_or_default();
        let linked = view.as_ref().and_then(sorting_of);
        let me = cx.entity().downgrade();
        let rows: Vec<_> = runs
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let on = linked.as_ref() == Some(p);
                let name = file_label(p).trim_end_matches(".sorting.zarr").to_string();
                let (me, p) = (me.clone(), p.clone());
                h_flex()
                    .id(("sorting-run", i))
                    .h(px(26.))
                    .px_2()
                    .gap_1p5()
                    .rounded_md()
                    .cursor_pointer()
                    .when(on, |d| d.bg(accent))
                    .child(Icon::new(gpui_kit::assets::IconName::Activity).xsmall().text_color(muted))
                    .child(div().flex_1().min_w_0().truncate().text_xs().child(name))
                    .on_click(move |_, _, cx| {
                        let _ = me.update(cx, |w, cx| w.show_run(p.clone(), cx));
                    })
            })
            .collect();
        let store = self.store.clone();
        let _ = border;
        v_flex()
            .id("sorting-runs")
            .flex_none()
            .gap_0p5()
            .child(
                h_flex()
                    .h(px(24.))
                    .child(div().flex_1().text_xs().font_weight(FontWeight::SEMIBOLD).text_color(muted).child("RUNS"))
                    .child(
                        Button::new("sorting-to-curation")
                            .ghost()
                            .xsmall()
                            .icon(Icon::new(gpui_kit::assets::IconName::Microscope))
                            .label("Curate")
                            .tooltip("Judge and edit the shown run's units")
                            .disabled(linked.is_none())
                            .on_click(move |_, _, cx| {
                                store.update(cx, |s, cx| s.set_workspace(Workspace::Curation, cx))
                            }),
                    ),
            )
            .when(rows.is_empty(), |d| {
                d.child(div().px_1().text_xs().text_color(muted).child("None yet: Run above. Each run is kept here."))
            })
            .children(rows)
    }

    fn units(&self, sorting: &SortingData, cx: &mut Context<Self>) -> impl IntoElement + use<> {
        let t = cx.theme();
        let (muted, border, bg) = (t.muted_foreground, t.border, t.background);
        let palette = self.store.read(cx).palette();
        let channel = self.channel;
        let n_units = channel.map_or(0, |c| Self::channel_units(sorting, c).len());
        let cards = self.cards.iter().map(|(u, image)| {
            let info = &sorting.units[*u].info;
            v_flex()
                .w(px(CARD_W))
                .flex_none()
                .rounded_md()
                .border_1()
                .border_color(border)
                .bg(bg)
                .overflow_hidden()
                .child(
                    h_flex()
                        .h(px(24.))
                        .px_2()
                        .gap_1p5()
                        .child(div().size(px(8.)).rounded_full().bg(color(palette.unit(*u))))
                        .child(
                            div().text_xs().font_weight(FontWeight::SEMIBOLD).child(format!("Unit {}", info.unit_id)),
                        )
                        .child(div().flex_1())
                        .child(div().text_xs().text_color(muted).child(info.quality_label.clone())),
                )
                .child(img(image.clone()).w(px(CARD_W)).h(px(CARD_IMG_H)))
                .child(h_flex().h(px(22.)).px_2().text_xs().text_color(muted).child(format!(
                    "spikes {} · {:.2} Hz · SNR {}",
                    info.num_spikes,
                    info.firing_rate_hz,
                    if info.snr.is_finite() { format!("{:.1}", info.snr) } else { "—".into() }
                )))
        });
        let title = match channel {
            Some(c) => format!(
                "Channel {c} · {n_units} unit{}{}",
                if n_units == 1 { "" } else { "s" },
                if n_units > MAX_CARDS { format!(" (largest {MAX_CARDS} shown)") } else { String::new() }
            ),
            None => "Pick a channel on the right".to_string(),
        };
        v_flex()
            .id("sorting-units")
            .flex_1()
            .min_w_0()
            .h_full()
            .overflow_y_scroll()
            .p_3()
            .gap_3()
            .child(
                h_flex()
                    .gap_2()
                    .child(div().text_sm().font_weight(FontWeight::SEMIBOLD).child(title))
                    .when(self.computing, |d| d.child(div().text_xs().text_color(muted).child("Reading spikes…"))),
            )
            .child(h_flex().flex_wrap().gap_2().children(cards))
            .child(
                v_flex()
                    .gap_1()
                    .child(
                        div()
                            .text_xs()
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(muted)
                            .child("CLUSTERS · PC1 × PC2 of the channel's spikes (unsorted grey)"),
                    )
                    .child(match &self.clusters {
                        Some(i) => img(i.clone()).w(px(480.)).h(px(360.)).rounded_md().into_any_element(),
                        None => div().h(px(120.)).text_xs().text_color(muted).child("—").into_any_element(),
                    }),
            )
    }

    fn channels(&self, sorting: &SortingData, cx: &mut Context<Self>) -> impl IntoElement + use<> {
        let t = cx.theme();
        let (muted, border, accent) = (t.muted_foreground, t.border, t.accent);
        let palette = self.store.read(cx).palette();
        // Channel → its units (largest first) and spikes
        let mut by: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for u in sorting.alive() {
            by.entry(sorting.units[u].info.primary_channel).or_default().push(u);
        }
        let me = cx.entity().downgrade();
        let rows = by.into_iter().map(|(c, mut units)| {
            units.sort_by_key(|&u| std::cmp::Reverse(sorting.units[u].info.num_spikes));
            let spikes: usize = units.iter().map(|&u| sorting.units[u].info.num_spikes).sum();
            let on = self.channel == Some(c);
            let me = me.clone();
            h_flex()
                .id(("sorting-channel", c))
                .h(px(24.))
                .px_2()
                .gap_2()
                .cursor_pointer()
                .rounded_sm()
                .when(on, |d| d.bg(accent))
                .child(div().w(px(40.)).text_xs().font_weight(FontWeight::SEMIBOLD).child(format!("{c}")))
                .child(h_flex().w(px(80.)).gap_0p5().children(
                    units.iter().take(6).map(|&u| div().size(px(8.)).rounded_full().bg(color(palette.unit(u)))),
                ))
                .child(div().w(px(24.)).text_xs().text_color(muted).child(units.len().to_string()))
                .child(div().flex_1().text_xs().text_color(muted).text_right().child(spikes.to_string()))
                .on_click(move |_, _, cx| {
                    let _ = me.update(cx, |w, cx| w.pick_channel(c, cx));
                })
        });
        v_flex()
            .flex_1()
            .min_h_0()
            .child(
                h_flex()
                    .h(px(28.))
                    .flex_none()
                    .px_2()
                    .gap_2()
                    .border_b_1()
                    .border_color(border)
                    .text_xs()
                    .font_weight(FontWeight::SEMIBOLD)
                    .text_color(muted)
                    .child(div().w(px(40.)).child("Ch"))
                    .child(div().w(px(80.)).child("Units"))
                    .child(div().w(px(24.)).child("#"))
                    .child(div().flex_1().text_right().child("Spikes")),
            )
            .child(v_flex().id("sorting-channel-list").flex_1().min_h_0().overflow_y_scroll().p_1().children(rows))
    }
}

impl Render for SortingWorkspace {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let (bg, border, muted) = (cx.theme().background, cx.theme().border, cx.theme().muted_foreground);
        let (controls, parameters) = self.control_grid(window, cx);
        let (left_w, right_w, left_open, right_open) = {
            let s = self.store.read(cx);
            (
                s.panel_width("sorting.left", LEFT_W),
                s.panel_width("sorting.right", RIGHT_W),
                s.panel_open("sorting.left"),
                s.panel_open("sorting.right"),
            )
        };
        let sorting = self.sorting(cx);
        let me = cx.entity().downgrade();
        let tab = |id: &'static str, label: &'static str, which: CenterTab| {
            let me = me.clone();
            Button::new(id).ghost().small().label(label).selected(self.tab == which).on_click(move |_, _, cx| {
                let _ = me.update(cx, |w, cx| w.set_tab(which, cx));
            })
        };
        let tabs = h_flex()
            .h(px(36.))
            .flex_none()
            .px_2()
            .gap_1()
            .border_b_1()
            .border_color(border)
            .child(tab("sorting-tab-channel", "Channels", CenterTab::Channel))
            .child(tab("sorting-tab-templates", "Templates", CenterTab::Templates))
            .child(tab("sorting-tab-compare", "Compare runs", CenterTab::Compare));
        let centre: AnyElement = match (&sorting, self.tab) {
            (Some(s), CenterTab::Channel) => h_flex()
                .flex_1()
                .min_h_0()
                .child(
                    div()
                        .w(px(CHANNELS_W))
                        .flex_none()
                        .h_full()
                        .border_r_1()
                        .border_color(border)
                        .child(self.channels(s, cx)),
                )
                .child(self.units(s, cx))
                .into_any_element(),
            (Some(_), CenterTab::Templates) => {
                div().flex_1().min_h_0().p_2().child(self.grid.clone()).into_any_element()
            }
            (Some(s), CenterTab::Compare) => self.compare_view(s, cx),
            (None, _) => div()
                .flex_1()
                .child(EmptyState::new(
                    gpui_kit::assets::IconName::SlidersHorizontal,
                    "No sorting shown yet",
                    "Choose a sorter and a part of the recording on the left, its parameters on the right, then Run.",
                ))
                .into_any_element(),
        };
        let _ = muted;
        let left_rail = rail(vec![toggle_item(
            &self.store,
            "sorting.left",
            Icon::new(gpui_kit::assets::IconName::SlidersHorizontal),
            "Sorter, part of the recording, runs",
            cx,
        )]);
        let right_rail = rail(vec![toggle_item(
            &self.store,
            "sorting.right",
            Icon::new(gpui_kit::assets::IconName::Settings2),
            "The sorter's parameters",
            cx,
        )]);
        // The rails, panels, the centre and the strip are cards on the chrome, PANE_GAP apart
        // (kitchen-ui); a side panel starts after the padding, its rail and a gap
        let side_offset = PANE_GAP + RAIL_W + PANE_GAP;
        let card = || div().rounded(px(RADIUS_LG)).overflow_hidden().bg(bg);
        v_flex()
            .id("sorting-workspace")
            .size_full()
            .p(px(PANE_GAP))
            .gap(px(PANE_GAP))
            .bg(dspk_app_api::ui::theme::color::chrome())
            .on_drag_move(cx.listener(|this, e: &DragMoveEvent<PanelResize>, _, cx| {
                follow_panel_drag(&this.store, e, cx);
                cx.notify();
                this.strip.update(cx, |_, cx| cx.notify());
            }))
            .child(
                h_flex()
                    .flex_1()
                    .min_h_0()
                    .gap(px(PANE_GAP))
                    .child(left_rail)
                    .when(left_open, |d| {
                        d.child(card().relative().w(px(left_w)).flex_none().h_full().child(controls).child(panel_edge(
                            "sorting.left",
                            Side::Left,
                            side_offset,
                        )))
                    })
                    .child(card().flex().flex_col().flex_1().min_w_0().h_full().child(tabs).child(centre))
                    .when(right_open, |d| {
                        d.child(
                            card().relative().w(px(right_w)).flex_none().h_full().child(parameters).child(panel_edge(
                                "sorting.right",
                                Side::Right,
                                side_offset,
                            )),
                        )
                    })
                    .child(right_rail),
            )
            .child(self.strip.clone())
    }
}
