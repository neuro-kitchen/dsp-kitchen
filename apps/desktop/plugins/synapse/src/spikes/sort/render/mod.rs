//! The Sort mode's layout: rails, side panels, the centre's tabs, the strip.

use super::*;

mod cards;
mod chips;
mod controls;
mod run_card;
mod units;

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
                        .child(self.table.clone()),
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
            .on_drag_move(cx.listener(|this, e: &DragMoveEvent<PaneResize>, _, cx| {
                follow_pane_drag(&this.store, e, cx);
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
                        d.child(card().relative().w(px(left_w)).flex_none().h_full().child(controls).child(pane_edge(
                            "sorting.left",
                            PaneSide::Left,
                            side_offset,
                        )))
                    })
                    .child(card().flex().flex_col().flex_1().min_w_0().h_full().child(tabs).child(centre))
                    .when(right_open, |d| {
                        d.child(
                            card().relative().w(px(right_w)).flex_none().h_full().child(parameters).child(pane_edge(
                                "sorting.right",
                                PaneSide::Right,
                                side_offset,
                            )),
                        )
                    })
                    .child(right_rail),
            )
            .child(self.strip.clone())
    }
}
