//! Similar units: the units whose templates look most like the lead unit's (merge candidates);
//! a click adds or removes one, All and None in the header.

use super::*;

impl CurationPanel {
    /// The units most like the lead unit (template similarity): a click adds one to the
    /// selection or takes it out (the lead stays: the list is its), to compare or merge; All and
    /// None in the header.
    pub(super) fn similarity(&self, ws: &Entity<CurationWorkspace>, cx: &mut Context<Self>) -> AnyElement {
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
                    .child(
                        div()
                            .h(px(4.))
                            .w(px(80. * score.clamp(0.0, 1.0)))
                            .rounded_sm()
                            .bg(color(palette.instance(u as u64))),
                    )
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
