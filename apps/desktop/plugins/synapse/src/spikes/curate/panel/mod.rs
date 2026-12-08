//! One view of Curate mode as a dock panel: its body (a chart, the table, Similar units, the
//! template), its title and menu.

use super::*;
use kitchen_plot::gpui::ChartView;

mod chart;
mod similar;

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
