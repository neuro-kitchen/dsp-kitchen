//! A panel's chart: kitchen-plot's view (zoom, pan, lasso, picks) and what its events do here
//! (a lasso held for Split, a click picks the nearest spike).

use super::*;
use kitchen_plot::gpui::{ChartEvent, ChartView, Tool};

impl CurationPanel {
    /// What the chart view tells: a lasso closed (kept for **Split**), a click on the unit scatter
    /// (the nearest unit). Both after the event: the workspace notifies every panel, this one too.
    pub(super) fn on_chart(&mut self, chart: Entity<ChartView>, e: &ChartEvent, cx: &mut Context<Self>) {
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
    pub(super) fn chart_view(
        &mut self,
        chart: Arc<ChartGrid>,
        ws: &Entity<CurationWorkspace>,
        cx: &mut Context<Self>,
    ) -> AnyElement {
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
                let tool =
                    if matches!(self.kind, ViewKind::Amplitude | ViewKind::Features) { Tool::Lasso } else { Tool::Pan };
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
}
