//! "Add view or container": the dialog over the views, and the layouts it applies.

use gpui_kit::assets::IconName as Assets;

use super::*;

/// How [`ExploreView::arrange`] lays out the views (the dialog's containers: the dock has no empty
/// containers, so a container is a layout of the views there are).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Arrangement {
    /// One tab group holding every view.
    Tabs,
    /// Side by side, left to right.
    Horizontal,
    /// Stacked, top to bottom.
    Vertical,
    /// Rows of up to ⌈√n⌉ views.
    Grid,
}

/// What a row of the dialog does: arrange the views, or add a view.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Does {
    Arrange(Arrangement),
    Add(TimeViewKind),
    /// The recording's videos shown again, or a video added when it has none shown.
    Video,
}

/// A row of the dialog, as shown.
struct DialogRow {
    does: Does,
    id: String,
    icon: Assets,
    title: &'static str,
    text: String,
    enabled: bool,
}

impl ExploreView {
    /// Lays the views out as `how` (in the order they were added).
    pub fn arrange(&mut self, how: Arrangement, window: &mut Window, cx: &mut Context<Self>) {
        let order: Vec<ViewId> = self.vm.read(cx).views.iter().map(|v| v.read(cx).id()).collect();
        let panels: Vec<Entity<TracePanel>> = order.iter().filter_map(|id| self.panels.get(id).cloned()).collect();
        if panels.is_empty() {
            return;
        }
        let group = |p: &Entity<TracePanel>, cx: &App| DockLayout::tabs().panel_view(panel_handle(p.clone()), cx);
        let layout = match how {
            Arrangement::Tabs => {
                panels.iter().fold(DockLayout::tabs(), |l, p| l.panel_view(panel_handle(p.clone()), cx))
            }
            Arrangement::Horizontal => panels.iter().fold(DockLayout::h_split(), |l, p| l.child(group(p, cx), None)),
            Arrangement::Vertical => panels.iter().fold(DockLayout::v_split(), |l, p| l.child(group(p, cx), None)),
            Arrangement::Grid => {
                let cols = (panels.len() as f64).sqrt().ceil().max(1.0) as usize;
                panels.chunks(cols).fold(DockLayout::v_split(), |l, row| {
                    l.child(row.iter().fold(DockLayout::h_split(), |r, p| r.child(group(p, cx), None)), None)
                })
            }
        };
        self.dock.update(cx, |d, cx| d.set_center(layout, window, cx));
        cx.notify();
    }

    /// Opens or closes "Add view or container".
    pub fn set_add_dialog(&mut self, open: bool, cx: &mut Context<Self>) {
        if self.add_dialog != open {
            self.add_dialog = open;
            cx.notify();
        }
    }

    /// Opens "Add view or container" with the keyboard on it (the first row it can run highlighted).
    pub fn open_add_dialog(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.dialog_cursor = self.dialog_rows(cx).iter().position(|r| r.enabled).unwrap_or(0);
        self.set_add_dialog(true, cx);
        window.focus(&self.dialog_focus, cx);
    }

    /// The dialog's rows in order: the containers, the view kinds, a video.
    fn dialog_rows(&self, cx: &App) -> Vec<DialogRow> {
        let s = self.store.read(cx);
        // Arranging needs views; a raster, units on the focused view's source
        let has_views = !self.vm.read(cx).views.is_empty();
        let units = s.active_view().is_some_and(|v| crate::plugin::layers(s, v, cx).units);
        let source = self
            .vm
            .read(cx)
            .focused
            .as_ref()
            .map(|f| f.read(cx).view.source.clone())
            .or_else(|| s.sources().map(|ss| ss.default_entry().id.clone()));
        let source_name =
            source.as_ref().and_then(|id| s.sources().map(|ss| ss.entry(id).name.clone())).unwrap_or_default();
        let on =
            |what: &str| if source_name.is_empty() { what.to_string() } else { format!("{what} of {source_name}") };
        let container = |how, icon, title: &'static str, text: &str| DialogRow {
            does: Does::Arrange(how),
            id: format!("add-container-{}", title.to_lowercase()),
            icon,
            title,
            text: text.into(),
            enabled: has_views,
        };
        let view = |does, icon, title: &'static str, text: String, enabled| DialogRow {
            does,
            id: format!("add-view-kind-{}", title.to_lowercase()),
            icon,
            title,
            text,
            enabled,
        };
        let raster = if units {
            on("Spike times by unit")
        } else {
            "Needs a linked sorting (Timeline: + → Sorting…)".to_string()
        };
        let video = match s.videos().len() {
            _ if cfg!(target_family = "wasm") => "In the desktop app".to_string(),
            0 => "Add a camera's video of the recording…".to_string(),
            1 => "The recording's video (or add one)".to_string(),
            _ => "The recording's videos (or add one)".to_string(),
        };
        let can_video = s.recording.is_some() && cfg!(not(target_family = "wasm"));
        vec![
            container(Arrangement::Tabs, Assets::AppWindow, "Tabs", "Every view as a tab of one group"),
            container(Arrangement::Horizontal, Assets::Columns2, "Horizontal", "Every view side by side"),
            container(Arrangement::Vertical, Assets::Rows2, "Vertical", "Every view stacked"),
            container(Arrangement::Grid, Assets::LayoutGrid, "Grid", "Every view in a grid"),
            view(Does::Add(TimeViewKind::Traces), Assets::AudioWaveform, "Traces", on("The signals"), true),
            view(Does::Add(TimeViewKind::Heatmap), Assets::Flame, "Heatmap", on("Amplitude by channel and time"), true),
            view(Does::Add(TimeViewKind::Raster), Assets::ChartGantt, "Raster", raster, units),
            view(Does::Video, Assets::Camera, "Video", video, can_video),
        ]
    }

    /// Runs a row of the dialog, which then closes (a new view opens the Inspector, to pick its
    /// source).
    fn activate(&mut self, does: Does, window: &mut Window, cx: &mut Context<Self>) {
        self.set_add_dialog(false, cx);
        match does {
            Does::Arrange(how) => self.arrange(how, window, cx),
            Does::Add(kind) => {
                self.vm.update(cx, |vm, cx| {
                    vm.add(kind, cx);
                });
                self.show_right(RightPanel::Inspector, cx);
            }
            #[cfg(not(target_family = "wasm"))]
            Does::Video => self.add_or_show_videos(window, cx),
            #[cfg(target_family = "wasm")]
            Does::Video => {}
        }
    }

    /// The dialog's keys: Esc closes, ↑ / ↓ move between the rows it can run, Enter runs one.
    fn dialog_key(&mut self, e: &gpui_kit::KeyDownEvent, window: &mut Window, cx: &mut Context<Self>) {
        let rows = self.dialog_rows(cx);
        let enabled: Vec<usize> = rows.iter().enumerate().filter(|(_, r)| r.enabled).map(|(i, _)| i).collect();
        let at = enabled.iter().position(|&i| i == self.dialog_cursor);
        match e.keystroke.key.as_str() {
            "escape" => self.set_add_dialog(false, cx),
            "down" | "up" if !enabled.is_empty() => {
                let n = enabled.len();
                let next = match (at, e.keystroke.key.as_str()) {
                    (Some(i), "down") => (i + 1) % n,
                    (Some(i), _) => (i + n - 1) % n,
                    (None, "down") => 0,
                    (None, _) => n - 1,
                };
                self.dialog_cursor = enabled[next];
                cx.notify();
            }
            "enter" => {
                if let Some(row) = rows.get(self.dialog_cursor).filter(|r| r.enabled) {
                    self.activate(row.does, window, cx);
                }
            }
            _ => return,
        }
        cx.stop_propagation();
    }

    /// "Add view…": opens "Add view or container".
    pub(super) fn add_view_button(&self, id: &'static str, cx: &mut Context<Self>) -> impl IntoElement + use<> {
        let me = cx.entity().downgrade();
        Button::new(id)
            .ghost()
            .small()
            .icon(IconName::Plus)
            .label("Add view…")
            .tooltip("Add a view, or arrange the views")
            .on_click(move |_, window, cx| {
                let _ = me.update(cx, |e, cx| e.open_add_dialog(window, cx));
            })
    }

    /// "Add view or container" (as Rerun's): containers arrange the views; a view kind adds a
    /// view beside the focused one, on its source (changed in the Inspector, which opens).
    pub(super) fn add_dialog(&self, cx: &mut Context<Self>) -> impl IntoElement + use<> {
        let t = cx.theme();
        let (muted, border, popover) = (t.muted_foreground, t.border, t.popover);
        let me = cx.entity().downgrade();
        let close = {
            let me = me.clone();
            move |_: &mut Window, cx: &mut App| {
                let _ = me.update(cx, |e, cx| e.set_add_dialog(false, cx));
            }
        };
        let (mut containers, mut views) = (Vec::new(), Vec::new());
        for (ix, r) in self.dialog_rows(cx).iter().enumerate() {
            let part = if matches!(r.does, Does::Arrange(_)) { &mut containers } else { &mut views };
            part.push(self.dialog_row(ix, r, cx).into_any_element());
        }
        let heading = |text: &'static str, hint: &'static str| {
            v_flex()
                .px_2()
                .pt_3()
                .pb_1()
                .child(div().text_xs().font_weight(gpui_kit::FontWeight::SEMIBOLD).child(text))
                .child(div().text_xs().text_color(muted).child(hint))
        };
        let card = v_flex()
            .id("add-view-dialog")
            .test_support()
            .occlude()
            .w(px(440.))
            .max_h(px(620.))
            .overflow_y_scroll()
            .p_2()
            .rounded_lg()
            .border_1()
            .border_color(border)
            .bg(popover)
            .shadow_lg()
            .track_focus(&self.dialog_focus)
            .on_key_down(cx.listener(Self::dialog_key))
            .on_mouse_down(gpui_kit::MouseButton::Left, |_, _, cx| cx.stop_propagation())
            .child(
                h_flex()
                    .px_2()
                    .py_1()
                    .justify_between()
                    .child(
                        h_flex()
                            .gap_2()
                            .items_baseline()
                            .child(
                                div()
                                    .text_sm()
                                    .font_weight(gpui_kit::FontWeight::SEMIBOLD)
                                    .child("Add view or container"),
                            )
                            .child(div().text_xs().text_color(muted).child("↑ ↓ Enter · Esc")),
                    )
                    .child(
                        Button::new("add-view-close").ghost().small().icon(IconName::Close).tooltip("Close").on_click(
                            {
                                let close = close.clone();
                                move |_, w, cx| close(w, cx)
                            },
                        ),
                    ),
            )
            .child(heading("Containers", "Arrange the views"))
            .children(containers)
            .child(div().mx_2().my_2().h(px(1.)).bg(border))
            .child(heading("Views", "Added beside the focused view; change its source in the Inspector"))
            .children(views)
            .child(div().mx_2().my_2().h(px(1.)).bg(border))
            .child({
                let (vm, store) = (self.vm.clone(), self.store.clone());
                let (me2, me3) = (me.clone(), me.clone());
                h_flex()
                    .px_1()
                    .gap_1()
                    .child(Button::new("add-view-reset").ghost().small().label("Reset to suggested layout").on_click(
                        move |_, _, cx| {
                            vm.update(cx, |vm, cx| vm.reset_layout(cx));
                            let _ = me2.update(cx, |e, cx| e.set_add_dialog(false, cx));
                        },
                    ))
                    .child(
                        Button::new("add-view-pipeline")
                            .ghost()
                            .small()
                            .label("New stream: branch in Pipeline…")
                            .on_click(move |_, _, cx| {
                                store.update(cx, |s, cx| {
                                    s.set_workspace(crate::navigation::route::Workspace::Pipeline, cx)
                                });
                                let _ = me3.update(cx, |e, cx| e.set_add_dialog(false, cx));
                            }),
                    )
            });
        // The backdrop over the views closes it
        div()
            .id("add-view-backdrop")
            .test_support()
            .absolute()
            .inset_0()
            .bg(gpui_kit::black().opacity(0.35))
            .flex()
            .items_start()
            .justify_center()
            .pt(px(48.))
            .on_mouse_down(gpui_kit::MouseButton::Left, move |_, w, cx| close(w, cx))
            .child(card)
    }

    /// A row: icon, title, one line of description (the highlighted one: the keyboard's); disabled
    /// rows say why.
    fn dialog_row(&self, ix: usize, row: &DialogRow, cx: &Context<Self>) -> impl IntoElement + use<> {
        let t = cx.theme();
        let (muted, border, hover, fg) = (t.muted_foreground, t.border, t.accent, t.foreground);
        let (does, enabled) = (row.does, row.enabled);
        h_flex()
            .id(SharedString::from(row.id.clone()))
            .test_support()
            .min_h(px(48.))
            .px_2()
            .gap_3()
            .rounded_md()
            .when(enabled && ix == self.dialog_cursor, |d| d.bg(hover))
            .when(enabled, |d| {
                d.cursor_pointer()
                    .hover(move |d| d.bg(hover))
                    .on_click(cx.listener(move |e, _, window, cx| e.activate(does, window, cx)))
            })
            .when(!enabled, |d| d.opacity(0.5))
            .child(
                div()
                    .flex_none()
                    .size(px(32.))
                    .rounded_md()
                    .border_1()
                    .border_color(border)
                    .flex()
                    .items_center()
                    .justify_center()
                    .child(Icon::new(row.icon.clone()).text_color(fg)),
            )
            .child(
                v_flex()
                    .min_w_0()
                    .child(div().text_sm().font_weight(gpui_kit::FontWeight::MEDIUM).child(row.title))
                    .child(div().text_xs().text_color(muted).truncate().child(row.text.clone())),
            )
    }
}
