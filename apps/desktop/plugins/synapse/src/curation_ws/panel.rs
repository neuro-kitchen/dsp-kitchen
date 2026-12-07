use super::*;

/// One view of the Curation workspace as a dock panel.
pub struct CurationPanel {
    pub(super) ws: WeakEntity<CurationWorkspace>,
    /// The workspace's flag: set while it rebuilds the dock.
    pub(super) relayout: std::rc::Rc<std::cell::Cell<bool>>,
    pub(super) kind: ViewKind,
    pub(super) focus: FocusHandle,
    /// The lasso drawn on the plot (fractions of the plot area): while drawing, then while it
    /// waits for **Split**.
    pub(super) lasso: Vec<(f32, f32)>,
    /// A lasso is being drawn (the button is down).
    pub(super) drawing: bool,
    pub(super) plot: std::rc::Rc<std::cell::Cell<gpui_kit::Bounds<gpui_kit::Pixels>>>,
    /// The visible range (`None`: everything), the drawn image and what it was drawn for.
    pub(super) view: Option<Range2>,
    pub(super) image: Option<Arc<RenderImage>>,
    pub(super) drawn: Option<(*const ChartGrid, [u32; 4], u32, u32)>,
    /// A pan in progress: the pointer and the range when it began.
    pub(super) pan: Option<((f32, f32), Range2)>,
    pub(super) _draw: Option<Task<()>>,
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

/// Zoom per pixel of wheel movement.
const ZOOM_PER_PX: f32 = 0.003;

impl CurationPanel {
    fn range(&self, chart: &ChartGrid) -> Range2 {
        self.view.unwrap_or_else(|| chart.full())
    }

    /// Fractions (0–1) of the plot area under `p`.
    fn frac(&self, p: gpui_kit::Point<gpui_kit::Pixels>) -> (f32, f32) {
        let b = self.plot.get();
        (
            ((p.x - b.origin.x).as_f32() / b.size.width.as_f32().max(1.0)).clamp(0.0, 1.0),
            ((p.y - b.origin.y).as_f32() / b.size.height.as_f32().max(1.0)).clamp(0.0, 1.0),
        )
    }

    /// Draws the chart for the visible range at the plot area's size, in the background.
    fn draw(&mut self, chart: &Arc<ChartGrid>, palette: Palette, cx: &mut Context<Self>) {
        let b = self.plot.get().size;
        let (w, h) = ((b.width.as_f32() * 1.5) as u32, (b.height.as_f32() * 1.5) as u32);
        if w < 8 || h < 8 {
            // Not laid out yet: the plot area's first layout asks for a frame (see `chart_view`)
            return;
        }
        let r = self.range(chart);
        let key = (Arc::as_ptr(chart), [r.x.0.to_bits(), r.x.1.to_bits(), r.y.0.to_bits(), r.y.1.to_bits()], w, h);
        if self.drawn == Some(key) {
            return;
        }
        self.drawn = Some(key);
        let chart = chart.clone();
        let work =
            cx.background_spawn(async move { plots::to_image(crate::chart::draw(&chart, &r, w, h, &palette, 1.5)) });
        self._draw = Some(cx.spawn(async move |this, cx| {
            let image = work.await;
            let _ = this.update(cx, |p, cx| {
                p.image = image;
                cx.notify();
            });
        }));
    }

    /// A chart: the plot area (zoom with the wheel — Shift: x only, Alt: y only —, drag to pan,
    /// double-click to see everything; Amplitude: drag draws a lasso, Shift+drag pans), its axes
    /// as text, a legend of the selected units.
    fn chart_view(
        &mut self,
        chart: Arc<ChartGrid>,
        ws: &Entity<CurationWorkspace>,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let t = cx.theme();
        let (muted, fg, line, border) = (t.muted_foreground, t.foreground, t.primary, t.border);
        let (palette, selected, ids) = {
            let w = ws.read(cx);
            let ids: Vec<usize> = w
                .sorting(cx)
                .map(|s| w.selected.iter().map(|&u| s.units[u].info.unit_id).collect())
                .unwrap_or_default();
            (w.store.read(cx).palette(), w.selected.clone(), ids)
        };
        self.draw(&chart, palette, cx);
        let r = self.range(&chart);
        let single = chart.cells.len() == 1;
        let y = if single { chart.cell_y(0, &r) } else { r.y };
        let lasso_mode = matches!(self.kind, ViewKind::Amplitude | ViewKind::Features);
        // Ticks as text around the plot area
        let xt: Vec<(f32, String)> = crate::chart::ticks(r.x, 6)
            .into_iter()
            .map(|v| ((v - r.x.0) / (r.x.1 - r.x.0), crate::chart::tick_label(v)))
            .filter(|(f, _)| (0.0..=1.0).contains(f))
            .collect();
        let yt: Vec<(f32, String)> = if single {
            crate::chart::ticks(y, 4)
                .into_iter()
                .map(|v| (1.0 - (v - y.0) / (y.1 - y.0), crate::chart::tick_label(v)))
                .filter(|(f, _)| (0.0..=1.0).contains(f))
                .collect()
        } else {
            Vec::new()
        };
        let first = &chart.cells[0];
        let (x_label, y_label) = (first.x_label.clone(), first.y_label.clone());
        let titles: Vec<(usize, String)> = chart
            .cells
            .iter()
            .enumerate()
            .filter(|(_, c)| !c.title.is_empty())
            .map(|(i, c)| (i, c.title.clone()))
            .collect();
        let (cols, rows) = (chart.cols.max(1), chart.rows());
        let cell = self.plot.clone();
        // The lasso stays drawn while it waits for Split on this view; otherwise it is gone
        let held_here = ws.read(cx).pending_split.as_ref().is_some_and(|(k, _, _)| *k == self.kind);
        if !self.drawing && !held_here {
            self.lasso.clear();
        }
        let lasso = self.lasso.clone();
        let chart2 = chart.clone();
        let me = cx.entity().downgrade();
        let plot = div()
            .id(SharedString::from(format!("chart-{:?}", self.kind)))
            .relative()
            .flex_1()
            .min_w_0()
            .h_full()
            .when(lasso_mode, |d| d.cursor_crosshair())
            .on_scroll(cx.listener(move |this, e: &gpui_kit::ScrollEvent, _, cx| {
                let d = e.delta.pixel_delta(px(20.)).y.as_f32();
                let factor = (d * ZOOM_PER_PX).exp();
                let (fx, fy) = this.frac(e.position);
                let mut r = this.range(&chart2);
                if !e.modifiers.alt {
                    r.x = crate::chart::zoom(r.x, factor, fx);
                }
                if !e.modifiers.shift {
                    r.y = crate::chart::zoom(r.y, factor, 1.0 - fy);
                }
                this.view = Some(r);
                cx.stop_propagation();
                cx.notify();
            }))
            .on_mouse_down(
                gpui_kit::MouseButton::Left,
                cx.listener(move |this, e: &gpui_kit::MouseDownEvent, _, cx| {
                    if e.click_count == 2 {
                        this.view = None;
                        cx.notify();
                        return;
                    }
                    let f = this.frac(e.position);
                    if lasso_mode && !e.modifiers.shift {
                        this.lasso = vec![f];
                        this.drawing = true;
                    } else if let Some(c) =
                        this.ws.upgrade().and_then(|w| w.read(cx).plots.charts.get(&this.kind).cloned())
                    {
                        this.pan = Some((f, this.range(&c)));
                    }
                    cx.notify();
                }),
            )
            .on_mouse_move(cx.listener(move |this, e: &gpui_kit::MouseMoveEvent, _, cx| {
                if e.pressed_button != Some(gpui_kit::MouseButton::Left) {
                    this.pan = None;
                    return;
                }
                let f = this.frac(e.position);
                if !this.lasso.is_empty() {
                    this.lasso.push(f);
                } else if let Some((start, r0)) = this.pan {
                    let (dx, dy) = (f.0 - start.0, f.1 - start.1);
                    let (sx, sy) = (r0.x.1 - r0.x.0, r0.y.1 - r0.y.0);
                    this.view = Some(Range2 {
                        x: (r0.x.0 - dx * sx, r0.x.1 - dx * sx),
                        y: (r0.y.0 + dy * sy, r0.y.1 + dy * sy),
                    });
                }
                cx.notify();
            }))
            .on_mouse_up(
                gpui_kit::MouseButton::Left,
                cx.listener(move |this, e: &gpui_kit::MouseUpEvent, _, cx| {
                    // The unit scatter: a press let go where it was is a click on the nearest unit
                    if let (ViewKind::UnitScatter, Some((start, r))) = (this.kind, this.pan) {
                        let f = this.frac(e.position);
                        if (f.0 - start.0).hypot(f.1 - start.1) < 0.01 {
                            let (x, y) = (r.x.0 + f.0 * (r.x.1 - r.x.0), r.y.1 - f.1 * (r.y.1 - r.y.0));
                            let (ws, add, sx, sy) = (this.ws.clone(), e.modifiers.shift, r.x.1 - r.x.0, r.y.1 - r.y.0);
                            cx.defer(move |cx| {
                                let _ = ws.update(cx, |w, cx| w.pick_nearest(x, y, sx, sy, add, cx));
                            });
                        }
                    }
                    this.pan = None;
                    this.drawing = false;
                    let polygon = this.lasso.clone();
                    if polygon.len() < 3 {
                        this.lasso.clear();
                    }
                    if polygon.len() >= 3 {
                        if let Some(c) =
                            this.ws.upgrade().and_then(|w| w.read(cx).plots.charts.get(&this.kind).cloned())
                        {
                            // Plot fractions to the chart's units (time s, amplitude)
                            let r = this.range(&c);
                            let data: Vec<(f32, f32)> = polygon
                                .iter()
                                .map(|&(fx, fy)| (r.x.0 + fx * (r.x.1 - r.x.0), r.y.1 - fy * (r.y.1 - r.y.0)))
                                .collect();
                            // After this handler: the split re-computes and notifies every panel,
                            // this one included, which cannot be updated while it is handling the event
                            // Kept, drawn, until Split applies it (or another lasso replaces it)
                            let (ws, kind) = (this.ws.clone(), this.kind);
                            cx.defer(move |cx| {
                                let _ = ws.update(cx, |w, cx| w.hold_lasso(kind, data, cx));
                            });
                        }
                    }
                    cx.notify();
                }),
            )
            .child(
                gpui_kit::canvas(
                    move |b, _, cx| {
                        // A new size: draw again for it
                        let resized = cell.get().size != b.size;
                        cell.set(b);
                        if resized {
                            let _ = me.update(cx, |_, cx| cx.notify());
                        }
                    },
                    |_, _, _, _| {},
                )
                .absolute()
                .size_full(),
            )
            .children(self.image.clone().map(|i| img(i).absolute().top_0().left_0().size_full()))
            .children(titles.into_iter().map(|(i, title)| {
                let (fx, fy) = ((i % cols) as f32 / cols as f32, (i / cols) as f32 / rows as f32);
                div()
                    .absolute()
                    .left(gpui_kit::relative(fx))
                    .top(gpui_kit::relative(fy))
                    .px_1()
                    .text_xs()
                    .text_color(muted)
                    .child(title)
            }))
            .child(
                gpui_kit::canvas(
                    |_, _, _| {},
                    move |b, _, window, _| {
                        if lasso.len() < 2 {
                            return;
                        }
                        let at = |(x, y): (f32, f32)| {
                            gpui_kit::point(b.origin.x + b.size.width * x, b.origin.y + b.size.height * y)
                        };
                        let mut path = gpui_kit::PathBuilder::stroke(px(1.5));
                        path.move_to(at(lasso[0]));
                        for &p in &lasso[1..] {
                            path.line_to(at(p));
                        }
                        path.line_to(at(lasso[0]));
                        if let Ok(p) = path.build() {
                            window.paint_path(p, line);
                        }
                    },
                )
                .absolute()
                .size_full(),
            );
        let y_axis = div().relative().w(px(crate::chart::MARGIN_LEFT)).flex_none().h_full().children(
            yt.into_iter().map(|(f, label)| {
                div()
                    .absolute()
                    .right(px(6.))
                    .top(gpui_kit::relative(f))
                    .mt(px(-7.))
                    .text_xs()
                    .text_color(muted)
                    .child(label)
            }),
        );
        let x_axis = div()
            .relative()
            .h(px(16.))
            .flex_none()
            .ml(px(crate::chart::MARGIN_LEFT))
            .mr(px(crate::chart::MARGIN_RIGHT))
            .children(xt.into_iter().map(|(f, label)| {
                div().absolute().left(gpui_kit::relative(f)).ml(px(-12.)).text_xs().text_color(muted).child(label)
            }));
        let legend = h_flex().h(px(22.)).flex_none().px_2().gap_3().overflow_hidden().children(
            selected.iter().zip(&ids).take(6).map(|(&u, id)| {
                h_flex()
                    .gap_1()
                    .flex_none()
                    .child(div().size(px(8.)).rounded_full().bg(color(palette.unit(u))))
                    .child(div().text_xs().text_color(fg).child(format!("Unit {id}")))
            }),
        );
        let hint = if lasso_mode {
            "Drag: lasso, then Split · Shift+drag: move · wheel: zoom · double-click: all"
        } else {
            "Wheel: zoom (Shift: x, Alt: y) · drag: move · double-click: all"
        };
        v_flex()
            .size_full()
            .bg(color(palette.background))
            .child(legend)
            .child(
                h_flex()
                    .flex_1()
                    .min_h_0()
                    .pr(px(crate::chart::MARGIN_RIGHT))
                    .pt(px(crate::chart::MARGIN_TOP))
                    .child(y_axis)
                    .child(plot),
            )
            .child(x_axis)
            .child(
                h_flex()
                    .h(px(20.))
                    .flex_none()
                    .px_2()
                    .gap_2()
                    .border_t_1()
                    .border_color(border)
                    .child(div().flex_none().text_xs().text_color(muted).child(format!("{y_label} vs {x_label}")))
                    .child(div().flex_1().min_w_0().truncate().text_xs().text_color(muted).text_right().child(hint)),
            )
            .into_any_element()
    }

    /// The units most like the lead unit (template similarity): a click adds one to the
    /// selection, to compare or merge.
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
        let me = self.ws.clone();
        v_flex()
            .id("similar-units")
            .size_full()
            .overflow_y_scroll()
            .p_1()
            .child(div().px_1().pb_1().text_xs().text_color(muted).child(format!(
                "Like unit {} (template similarity); click to add to the selection",
                sorting.units[lead].info.unit_id
            )))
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
                    .child(div().size(px(8.)).flex_none().rounded_full().bg(color(palette.unit(u))))
                    .child(div().w(px(56.)).text_xs().child(format!("Unit {}", info.unit_id)))
                    .child(div().w(px(44.)).text_xs().font_weight(FontWeight::SEMIBOLD).child(format!("{score:.2}")))
                    .child(div().h(px(4.)).w(px(80. * score.clamp(0.0, 1.0))).rounded_sm().bg(color(palette.unit(u))))
                    .child(div().flex_1().text_xs().text_color(muted).truncate().child(format!(
                        "{} · {} spikes · ch {}",
                        info.quality_label, info.num_spikes, info.primary_channel
                    )))
                    .on_click(move |_, _, cx| {
                        let _ = me.update(cx, |ws, cx| {
                            if !ws.selected.contains(&u) {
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
                p.view = None;
                cx.notify();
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
