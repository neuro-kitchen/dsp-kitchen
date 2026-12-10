use super::*;

/// dsp-kitchen's readings in the frame's status bar: the latest frame's numbers. Its own entity,
/// so a new frame redraws only this.
pub struct StatusReadings {
    pub(super) store: Entity<Store>,
    pub(super) _subs: Vec<Subscription>,
}

impl Render for StatusReadings {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let s = self.store.read(cx);
        let opening = s.opening.clone().map(|n| div().text_color(color::text_muted()).child(format!("Opening {n}…")));
        // The compute device (as lumen's): what it is, and whether a job is running on it
        let device = match (&s.device, &s.job) {
            (None, _) => "Finding the GPU…".to_string(),
            (Some(d), Some(_)) => format!("{} · working", d.label),
            (Some(d), None) => d.label.clone(),
        };
        let unread = s.unread_notifications;
        let total = s.notifications.len();
        let store = self.store.clone();
        let bell_label = if unread > 0 {
            unread.to_string()
        } else if total > 0 {
            total.to_string()
        } else {
            String::new()
        };
        let bell = h_flex()
            .id("status-notifications")
            .gap(px(theme::XS))
            .px_1()
            .rounded_sm()
            .items_center()
            .cursor_pointer()
            .text_color(if unread > 0 { cx.theme().foreground } else { color::text_muted() })
            .child(gpui_kit::component::Icon::new(IconName::Bell).small())
            .when(!bell_label.is_empty(), |d| d.child(bell_label))
            .tooltip(|w, cx| {
                gpui_kit::component::tooltip::Tooltip::new("Notifications & recent status messages").build(w, cx)
            })
            .on_click(move |_, _, cx| store.update(cx, |s, cx| s.toggle_notifications(cx)));
        h_flex()
            .gap(px(theme::LG))
            .items_center()
            .text_xs()
            .children(opening)
            .child(div().text_color(color::text_muted()).child(s.render_info.clone()))
            .child(meter(IconName::Gpu, device, "Where processing runs: the compute device (Settings › Compute)"))
            .child(bell)
    }
}

/// A status bar reading: an icon and its value, muted (as lumen's).
fn meter(icon: IconName, text: String, tip: &'static str) -> impl IntoElement {
    h_flex()
        .id(tip)
        .gap(px(theme::XS))
        .items_center()
        .text_color(color::text_muted())
        .child(gpui_kit::component::Icon::new(icon).small())
        .child(text)
        .tooltip(move |w, cx| gpui_kit::component::tooltip::Tooltip::new(tip).build(w, cx))
}

/// A view shown over the frame in a card; a click outside it, or its own close, runs `close`.
pub struct Modal {
    pub content: AnyView,
    pub close: Rc<dyn Fn(&mut Window, &mut App)>,
}

impl Render for Modal {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let t = cx.theme();
        let (bg, border) = (t.popover, t.border);
        let close = self.close.clone();
        div()
            .id("modal-overlay")
            .absolute()
            .size_full()
            .flex()
            .items_center()
            .justify_center()
            .bg(gpui_kit::hsla(0., 0., 0., 0.5))
            .on_click(move |_, w, cx| close(w, cx))
            .child(
                div()
                    .id("modal-card")
                    .p_4()
                    .rounded_lg()
                    .border_1()
                    .border_color(border)
                    .bg(bg)
                    .on_click(|_, _, cx| cx.stop_propagation())
                    .child(self.content.clone()),
            )
    }
}

/// The searchable Keyboard & mouse sheet (F1 / `?`, Spotlight-style).
pub struct HelpSheet {
    pub(super) query: Entity<gpui_kit::component::input::InputState>,
    pub(super) close: Rc<dyn Fn(&mut Window, &mut App)>,
    pub(super) _sub: Subscription,
}

impl HelpSheet {
    pub fn new(close: Rc<dyn Fn(&mut Window, &mut App)>, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let query = cx.new(|cx| {
            gpui_kit::component::input::InputState::new(window, cx)
                .placeholder("Search shortcuts… (e.g. zoom, merge, filter, undo)")
        });
        let sub = cx.subscribe(&query, |_, _, e: &gpui_kit::component::input::InputEvent, cx| {
            if matches!(e, gpui_kit::component::input::InputEvent::Change) {
                cx.notify();
            }
        });
        Self { query, close, _sub: sub }
    }
}

const CURATION_HELP: &[(&str, &str)] = &[
    ("Click / Ctrl+click", "Select a unit / add to selection"),
    ("↓ ↑ (J / K)", "Next / previous unit in Curation table"),
    ("Space / Shift+Space", "Next / previous most similar unit"),
    ("Alt+G · Alt+M · Alt+N · Alt+U", "Label unit good · mua · noise · unsorted"),
    ("G", "Merge selected units"),
    ("Ctrl+S", "Save curation log into .sorting.zarr"),
    ("? or H", "Toggle Curation shortcuts"),
];

impl Render for HelpSheet {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let t = cx.theme();
        let (muted, bg) = (t.muted_foreground, t.popover);
        let (c1, c2) = (self.close.clone(), self.close.clone());
        let q = self.query.read(cx).value().trim().to_ascii_lowercase();
        let mut groups: Vec<(&'static str, Vec<(&'static str, &'static str)>)> = HELP
            .iter()
            .map(|(g, rows)| {
                let filtered: Vec<_> = rows
                    .iter()
                    .copied()
                    .filter(|(k, w)| {
                        q.is_empty()
                            || k.to_ascii_lowercase().contains(&q)
                            || w.to_ascii_lowercase().contains(&q)
                            || g.to_ascii_lowercase().contains(&q)
                    })
                    .collect();
                (*g, filtered)
            })
            .filter(|(_, rows)| !rows.is_empty())
            .collect();
        let curation_rows: Vec<_> = CURATION_HELP
            .iter()
            .copied()
            .filter(|(k, w)| {
                q.is_empty()
                    || k.to_ascii_lowercase().contains(&q)
                    || w.to_ascii_lowercase().contains(&q)
                    || "curation".contains(&q)
            })
            .collect();
        if !curation_rows.is_empty() {
            groups.push(("Curation", curation_rows));
        }
        div()
            .id("help-overlay")
            .absolute()
            .size_full()
            .flex()
            .items_center()
            .justify_center()
            .bg(gpui_kit::hsla(0., 0., 0., 0.5))
            .on_click(move |_, w, cx| c1(w, cx))
            .child(
                v_flex()
                    .id("help")
                    .w(px(580.))
                    .max_h(px(620.))
                    .p_4()
                    .gap_3()
                    .rounded_lg()
                    .bg(bg)
                    .shadow_lg()
                    .on_click(|_, _, cx| cx.stop_propagation())
                    .child(div().text_lg().font_weight(FontWeight::SEMIBOLD).child("Keyboard & mouse"))
                    .child(gpui_kit::component::input::Input::new(&self.query).small().cleanable(true))
                    .child(
                        v_flex()
                            .id("help-rows")
                            .flex_1()
                            .min_h_0()
                            .gap_3()
                            .overflow_y_scroll()
                            .when(groups.is_empty(), |d| {
                                d.child(div().py_4().text_sm().text_color(muted).child("No matching shortcuts."))
                            })
                            .children(groups.into_iter().map(|(group, rows)| {
                                v_flex()
                                    .gap_1()
                                    .child(
                                        div()
                                            .text_xs()
                                            .font_weight(FontWeight::SEMIBOLD)
                                            .text_color(muted)
                                            .child(group),
                                    )
                                    .children(rows.into_iter().map(|(keys, what)| {
                                        h_flex()
                                            .gap_3()
                                            .child(
                                                div()
                                                    .w(px(230.))
                                                    .flex_none()
                                                    .text_sm()
                                                    .font_weight(FontWeight::MEDIUM)
                                                    .child(keys),
                                            )
                                            .child(div().flex_1().min_w_0().text_sm().child(what))
                                    }))
                            })),
                    )
                    .child(h_flex().justify_end().child(
                        Button::new("help-close").ghost().small().label("Close").on_click(move |_, w, cx| c2(w, cx)),
                    )),
            )
    }
}

/// About dsp-kitchen.
pub struct AboutSheet {
    pub(super) close: Rc<dyn Fn(&mut Window, &mut App)>,
}

impl Render for AboutSheet {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let t = cx.theme();
        let (muted, bg, border) = (t.muted_foreground, t.popover, t.border);
        let (c1, c2) = (self.close.clone(), self.close.clone());
        div()
            .id("about-overlay")
            .test_support()
            .absolute()
            .size_full()
            .flex()
            .items_center()
            .justify_center()
            .bg(gpui_kit::hsla(0., 0., 0., 0.5))
            .on_click(move |_, w, cx| c1(w, cx))
            .child(
                v_flex()
                    .id("about")
                    .w(px(440.))
                    .p_4()
                    .gap_3()
                    .rounded_lg()
                    .border_1()
                    .border_color(border)
                    .bg(bg)
                    .on_click(|_, _, cx| cx.stop_propagation())
                    .child(
                        h_flex()
                            .gap_3()
                            .items_center()
                            .child(gpui_kit::img(crate::ui::assets::BRAND_LOGO).size(px(56.)).flex_none())
                            .child(
                                v_flex()
                                    .gap_1()
                                    .child(h_flex().gap_2().items_center().child(div().text_lg().font_weight(FontWeight::SEMIBOLD).child("dsp-kitchen")).child(div().text_xs().text_color(muted).child(format!("v{}", env!("CARGO_PKG_VERSION")))))
                                    .child(div().text_xs().text_color(muted).child("by neuro-kitchen")),
                            ),
                    )
                    .child(div().text_sm().text_color(muted).child(
                        "Electrophysiology workbench built with GPUI and gpui-kit. Explore multi-channel recordings across docked time views and curate spike-sorting results.",
                    ))
                    .child(h_flex().justify_end().child(Button::new("about-close").outline().small().label("Close").on_click(move |_, w, cx| c2(w, cx)))),
            )
    }
}
