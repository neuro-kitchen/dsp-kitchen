//! Curate mode's layout: the toolbar, the dock of views, the strip; without a sorting, how to
//! get one.

use super::*;

mod conflict;
mod rail;
mod source;
mod toolbar;

impl Render for CurationWorkspace {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let t = cx.theme();
        let bg = t.background;
        let Some(sorting) = self.sorting(cx) else {
            let store_open = self.store.clone();
            let store_sort = self.store.clone();
            return div()
                .size_full()
                .child(
                    EmptyState::new(
                        gpui_kit::assets::IconName::Microscope,
                        "No sorting loaded",
                        "Open a .sorting.zarr or Phy folder (with or without its recording), or run a sorter in Sort.",
                    )
                    .child(
                        h_flex()
                            .gap_2()
                            .child(
                                Button::new("curation-open-sorting")
                                    .primary()
                                    .icon(IconName::FolderOpen)
                                    .label("Open sorting file…")
                                    .on_click(move |_, w, cx| {
                                        crate::explore_section::open_sorting_for_curation(&store_open, w, cx)
                                    }),
                            )
                            .child(Button::new("curation-go-sorting").ghost().label("Sort").on_click(
                                move |_, _, cx| crate::spikes::mode::open(&store_sort, crate::spikes::Mode::Sort, cx),
                            )),
                    ),
                )
                .into_any_element();
        };
        let toolbar = self.toolbar(&sorting, window, cx);
        let rail = self.rail(cx);
        v_flex()
            .id("curation-workspace")
            .track_focus(&self.focus)
            .on_key_down(cx.listener(Self::on_key))
            .on_drag_move(cx.listener(
                |this, e: &gpui_kit::DragMoveEvent<dspk_app_api::ui::widgets::PaneResize>, _, cx| {
                    dspk_app_api::ui::widgets::follow_pane_drag(&this.store, e, cx);
                    this.strip.update(cx, |_, cx| cx.notify());
                },
            ))
            .on_mouse_down(
                gpui_kit::MouseButton::Left,
                cx.listener(|this, _, window, cx| window.focus(&this.focus, cx)),
            )
            // The toolbar, the rail, the views and the bottom strip are cards on the chrome
            .size_full()
            .p(px(PANE_GAP))
            .gap(px(PANE_GAP))
            .bg(dspk_app_api::ui::theme::color::chrome())
            .child(div().flex_none().rounded(px(RADIUS_LG)).overflow_hidden().bg(bg).child(toolbar))
            .children(self.conflict_bar(cx))
            .children(self.kept_bar(cx))
            .child(
                h_flex().flex_1().min_h_0().gap(px(PANE_GAP)).child(rail).child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .h_full()
                        .rounded(px(RADIUS_LG))
                        .overflow_hidden()
                        .bg(bg)
                        .child(self.dock.clone()),
                ),
            )
            .child(self.strip.clone())
            .when(self.show_keys, |d| d.child(keys_help(cx)))
            .into_any_element()
    }
}
