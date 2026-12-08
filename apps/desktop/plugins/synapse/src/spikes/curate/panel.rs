use super::*;
use kitchen_plot::gpui::{ChartEvent, ChartView, Tool};

/// One view of the Curation workspace as a dock panel.
pub struct CurationPanel {
    pub(super) ws: WeakEntity<CurationWorkspace>,
    /// The workspace's flag: set while it rebuilds the dock.
    pub(super) relayout: std::rc::Rc<std::cell::Cell<bool>>,
    pub(super) kind: ViewKind,
    pub(super) focus: FocusHandle,
    /// The chart (kitchen-plot's view: zoom, pan, lasso, picks), made with the first chart.
    pub(super) chart: Option<Entity<ChartView>>,
    /// A lasso of this view waited for **Split** at the last frame.
    pub(super) held: bool,
    pub(super) _chart: Option<gpui_kit::Subscription>,
}

/// On the panel colour, as lumen's panels (the dock behind is not shown).
impl Render for CurationPanel {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let body = self.body(window, cx);
        div().size_full().bg(dspk_app_api::ui::theme::color::panel()).child(body)
    }
}

impl CurationPanel {
    fn body(&mut self, _: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        let Some(ws) = self.ws.upgrade() else { return div().into_any_element() };
        let muted = cx.theme().muted_foreground;
        if self.kind == ViewKind::Table {
            if ws.read(cx).sorting(cx).is_none() {
                return div().into_any_element();
            }
            return div().size_full().child(ws.read(cx).table.clone()).into_any_element();
        }
        if self.kind == ViewKind::Similarity {
            return self.similarity(&ws, cx);
        }
        if self.kind == ViewKind::Templates {
            return div().size_full().p_1().child(ws.read(cx).templates.clone()).into_any_element();
        }
        let (chart, computing, picked, mismatch) = {
            let w = ws.read(cx);
            (w.plots.charts.get(&self.kind).cloned(), w.computing, w.selected.len(), w.mismatch(cx))
        };
        // Views read from the recording at the sorting's spikes: none from another recording
        let reads_recording = matches!(
            self.kind,
            ViewKind::Waveforms | ViewKind::Features | ViewKind::FeatureGrid | ViewKind::TemplateFeatures
        );
        let not_this_recording = mismatch
            .filter(|_| reads_recording)
            .map(|why| format!("Needs the recording this sorting was made from: {why}"));
        // Why a view is empty, when it is not waiting for a selection
        let empty = match self.kind {
            _ if not_this_recording.is_some() => not_this_recording.as_deref().unwrap_or_default(),
            _ if computing => "Computing…",
            _ if picked == 0 => "Select units in the table",
            ViewKind::TemplateFeatures if picked < 2 => "Select two units (Ctrl+click in the table)",
            ViewKind::AmplitudeHist => "This sorting stores no spike amplitudes",
            ViewKind::UnitScatter => "This sorting has no probe positions",
            _ => "Select units in the table",
        };
        match chart {
            Some(c) => self.chart_view(c, &ws, cx),
            None => div()
                .size_full()
                .flex()
                .items_center()
                .justify_center()
                .px_4()
                .text_center()
                .text_sm()
                .text_color(muted)
                .child(empty.to_string())
                .into_any_element(),
        }
    }
}

impl CurationPanel {
    /// What the chart view tells: a lasso closed (kept for **Split**), a click on the unit scatter
    /// (the nearest unit). Both after the event: the workspace notifies every panel, this one too.
    fn on_chart(&mut self, chart: Entity<ChartView>, e: &ChartEvent, cx: &mut Context<Self>) {
        match e {
            ChartEvent::Lasso { polygon, .. } => {
                let (ws, kind, data) = (self.ws.clone(), self.kind, polygon.clone());
                cx.defer(move |cx| {
                    let _ = ws.update(cx, |w, cx| w.hold_lasso(kind, data, cx));
                });
            }
            ChartEvent::Picked { at: (x, y), add, .. } if self.kind == ViewKind::UnitScatter => {
                let r = chart.read(cx).range();
                let (ws, x, y, add, sx, sy) = (self.ws.clone(), *x, *y, *add, r.x.1 - r.x.0, r.y.1 - r.y.0);
                cx.defer(move |cx| {
                    let _ = ws.update(cx, |w, cx| w.pick_nearest(x, y, sx, sy, add, cx));
                });
            }
            _ => {}
        }
    }

    /// A chart: kitchen-plot's chart view (wheel zoom — Shift: x only, Alt: y only —, drag to pan,
    /// double-click for everything; Amplitude and Features: a lasso, Shift+drag pans; the unit
    /// scatter: a click picks the nearest unit), a legend of the selected units above it.
    fn chart_view(&mut self, chart: Arc<ChartGrid>, ws: &Entity<CurationWorkspace>, cx: &mut Context<Self>) -> AnyElement {
        let fg = cx.theme().foreground;
        let (palette, selected, ids, held) = {
            let w = ws.read(cx);
            let ids: Vec<usize> = w
                .sorting(cx)
                .map(|s| w.selected.iter().map(|&u| s.units[u].info.unit_id).collect())
                .unwrap_or_default();
            let held = w.pending_split.as_ref().is_some_and(|(k, _, _)| *k == self.kind);
            (w.store.read(cx).palette(), w.selected.clone(), ids, held)
        };
        let view = match &self.chart {
            Some(v) => {
                if !Arc::ptr_eq(v.read(cx).chart(), &chart) {
                    v.update(cx, |c, cx| c.set_chart(chart.clone(), true, cx));
                }
                v.clone()
            }
            None => {
                let tool = if matches!(self.kind, ViewKind::Amplitude | ViewKind::Features) { Tool::Lasso } else { Tool::Pan };
                let v = cx.new(|cx| {
                    let mut c = ChartView::new(chart.clone(), cx);
                    c.set_tool(tool, cx);
                    c
                });
                self._chart = Some(cx.subscribe(&v, Self::on_chart));
                self.chart = Some(v.clone());
                v
            }
        };
        view.update(cx, |c, cx| c.set_palette(Some(palette), cx));
        // The lasso stays drawn while it waits for Split on this view; then it goes
        if self.held && !held {
            view.update(cx, |c, cx| c.clear_lasso(cx));
        }
        self.held = held;
        let legend = h_flex().h(px(22.)).flex_none().px_2().gap_3().overflow_hidden().children(
            selected.iter().zip(&ids).take(6).map(|(&u, id)| {
                h_flex()
                    .gap_1()
                    .flex_none()
                    .child(div().size(px(8.)).rounded_full().bg(color(palette.instance(u as u64))))
                    .child(div().text_xs().text_color(fg).child(format!("Unit {id}")))
            }),
        );
        v_flex()
            .size_full()
            .bg(color(palette.background))
            .child(legend)
            .child(div().flex_1().min_h_0().child(view))
            .into_any_element()
    }

    /// The units most like the lead unit (template similarity): a click adds one to the
    /// selection or takes it out (the lead stays: the list is its), to compare or merge; All and
    /// None in the header.
    fn similarity(&self, ws: &Entity<CurationWorkspace>, cx: &mut Context<Self>) -> AnyElement {
        let t = cx.theme();
        let (muted, accent) = (t.muted_foreground, t.accent);
        let w = ws.read(cx);
        let (Some(sorting), Some(&lead)) = (w.sorting(cx), w.selected.first()) else {
            return div()
                .size_full()
                .p_3()
                .text_xs()
                .text_color(muted)
                .child("Select a unit: the units whose templates look most like it are listed here.")
                .into_any_element();
        };
        let palette = w.store.read(cx).palette();
        let selected = w.selected.clone();
        let list = similar(&sorting, lead, SIMILAR_MAX);
        let listed: Vec<usize> = list.iter().map(|&(u, _)| u).collect();
        let all_on = listed.iter().all(|u| selected.contains(u));
        let none_on = !listed.iter().any(|u| selected.contains(u));
        let me = self.ws.clone();
        let (me_all, me_none) = (me.clone(), me.clone());
        let header = h_flex()
            .px_1()
            .pb_1()
            .gap_1()
            .items_start()
            .child(div().flex_1().text_xs().text_color(muted).child(format!(
                "Like unit {} (template similarity); click to add or remove",
                sorting.units[lead].info.unit_id
            )))
            .child(
                Button::new("similar-all")
                    .xsmall()
                    .ghost()
                    .label("All")
                    .tooltip("Select every unit listed, with the lead")
                    .disabled(all_on)
                    .on_click(move |_, _, cx| {
                        let _ = me_all.update(cx, |ws, cx| ws.select_with_lead(&listed, cx));
                    }),
            )
            .child(
                Button::new("similar-none")
                    .xsmall()
                    .ghost()
                    .label("None")
                    .tooltip("Back to the lead unit alone")
                    .disabled(none_on)
                    .on_click(move |_, _, cx| {
                        let _ = me_none.update(cx, |ws, cx| ws.select_with_lead(&[], cx));
                    }),
            );
        v_flex()
            .id("similar-units")
            .size_full()
            .overflow_y_scroll()
            .p_1()
            .child(header)
            .children(list.into_iter().map(|(u, score)| {
                let info = &sorting.units[u].info;
                let on = selected.contains(&u);
                let me = me.clone();
                h_flex()
                    .id(("similar", u))
                    .h(px(ROW_H))
                    .px_2()
                    .gap_2()
                    .rounded_sm()
                    .cursor_pointer()
                    .when(on, |d| d.bg(accent))
                    .child(div().size(px(8.)).flex_none().rounded_full().bg(color(palette.instance(u as u64))))
                    .child(div().w(px(56.)).text_xs().child(format!("Unit {}", info.unit_id)))
                    .child(div().w(px(44.)).text_xs().font_weight(FontWeight::SEMIBOLD).child(format!("{score:.2}")))
                    .child(div().h(px(4.)).w(px(80. * score.clamp(0.0, 1.0))).rounded_sm().bg(color(palette.instance(u as u64))))
                    .child(div().flex_1().text_xs().text_color(muted).truncate().child(format!(
                        "{} · {} spikes · ch {}",
                        info.quality_label, info.num_spikes, info.primary_channel
                    )))
                    .on_click(move |_, _, cx| {
                        let _ = me.update(cx, |ws, cx| {
                            if u != lead {
                                ws.toggle_unit(u, cx);
                            }
                        });
                    })
            }))
            .into_any_element()
    }
}

impl EventEmitter<PanelEvent> for CurationPanel {}

impl Focusable for CurationPanel {
    fn focus_handle(&self, _: &App) -> FocusHandle {
        self.focus.clone()
    }
}

impl BasePanel for CurationPanel {
    fn panel_name(&self) -> &'static str {
        "dspk-app.curation-view"
    }

    /// The user closed this view (its tab). A rebuild of the dock also takes panels out, from
    /// inside the workspace's update: those are ignored (calling back into the workspace then
    /// would update it while it is being updated, the panic seen when adding plots).
    fn on_removed(&mut self, _: &mut Window, cx: &mut Context<Self>) {
        if self.relayout.get() {
            return;
        }
        let (kind, ws) = (self.kind, self.ws.clone());
        cx.defer(move |cx| {
            let _ = ws.update(cx, |ws, cx| ws.closed(kind, cx));
        });
    }
}

impl Panel for CurationPanel {
    fn title(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        self.kind.title()
    }

    /// The view's settings (⋯): zoom back to everything, and what the plot shows.
    fn dropdown_menu(&mut self, menu: PopupMenu, _: &mut Window, cx: &mut Context<Self>) -> PopupMenu {
        let me = cx.entity().downgrade();
        let ws = self.ws.clone();
        let settings = ws.upgrade().map(|w| w.read(cx).settings).unwrap_or_default();
        let mut menu = menu.item(PopupMenuItem::new("Show everything (double-click)").on_click(move |_, _, cx| {
            let _ = me.update(cx, |p, cx| {
                if let Some(c) = &p.chart {
                    c.update(cx, |c, cx| c.set_view(None, cx));
                }
            });
        }));
        let set = |label: String, on: bool, f: std::rc::Rc<dyn Fn(&mut PlotSettings)>| {
            let ws = ws.clone();
            PopupMenuItem::new(label).checked(on).on_click(move |_, _, cx| {
                let f = f.clone();
                let _ = ws.update(cx, |w, cx| w.set_settings(|s| f(s), cx));
            })
        };
        match self.kind {
            ViewKind::Acg | ViewKind::Correlograms => {
                menu = menu.separator().label("Window");
                for h in [10.0, 25.0, 50.0, 100.0, 250.0] {
                    menu = menu.item(set(
                        format!("± {h} ms"),
                        settings.ccg_half_ms == h,
                        std::rc::Rc::new(move |s| s.ccg_half_ms = h),
                    ));
                }
                menu = menu.separator().label("Bin");
                for b in [0.25, 0.5, 1.0, 2.0, 5.0] {
                    menu = menu.item(set(
                        format!("{b} ms"),
                        settings.ccg_bin_ms == b,
                        std::rc::Rc::new(move |s| s.ccg_bin_ms = b),
                    ));
                }
            }
            ViewKind::Isi => {
                menu = menu.separator().label("Range");
                for m in [10.0, 25.0, 50.0, 100.0, 500.0] {
                    menu = menu.item(set(
                        format!("0–{m} ms"),
                        settings.isi_max_ms == m,
                        std::rc::Rc::new(move |s| s.isi_max_ms = m),
                    ));
                }
                menu = menu.separator().label("Bin");
                for b in [0.1, 0.25, 0.5, 1.0, 5.0] {
                    menu = menu.item(set(
                        format!("{b} ms"),
                        settings.isi_bin_ms == b,
                        std::rc::Rc::new(move |s| s.isi_bin_ms = b),
                    ));
                }
            }
            ViewKind::Waveforms | ViewKind::Features => {
                menu = menu.separator().label("Spikes per unit");
                for n in [100usize, 300, 1000, 3000] {
                    menu =
                        menu.item(set(format!("{n}"), settings.spikes == n, std::rc::Rc::new(move |s| s.spikes = n)));
                }
            }
            _ => {}
        }
        menu
    }
}
