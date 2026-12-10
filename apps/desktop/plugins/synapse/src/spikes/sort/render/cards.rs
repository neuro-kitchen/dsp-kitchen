//! The Sort mode's cards on the left: **Settings** (what Run will do: the sorter, the part of the
//! recording, the probe, what it reads, the parameters changed, the device) and, while a sorter
//! runs, **Run** (its bar, stage and elapsed time, Cancel).

use super::*;

/// A card: a small-caps title over label · value lines.
pub(super) fn card(title: String, cx: &App) -> gpui_kit::Div {
    let t = cx.theme();
    v_flex()
        .gap_1p5()
        .p_3()
        .rounded(px(RADIUS_LG))
        .border_1()
        .border_color(t.border)
        .bg(t.background)
        .child(div().text_xs().font_weight(FontWeight::SEMIBOLD).text_color(t.muted_foreground).child(title))
}

pub(super) fn line(label: &'static str, value: impl Into<SharedString>, cx: &App) -> gpui_kit::Div {
    h_flex()
        .gap_2()
        .text_sm()
        .child(div().w(px(84.)).flex_none().text_color(cx.theme().muted_foreground).child(label))
        .child(div().flex_1().min_w_0().truncate().font_family(kitchen_ui::theme::fonts::MONO).child(value.into()))
}

impl SortingWorkspace {
    /// What Run will do.
    pub(super) fn settings_card(&self, cx: &App) -> AnyElement {
        let sorter = self.described.as_ref().and_then(|d| d.as_ref().ok()).and_then(|d| d.sorters.get(self.sorter));
        let part = self.range.read(cx).label(cx);
        let probe = state(cx).map_or(0, |s| s.read(cx).probe);
        let changed = self.changed_params(cx);
        let device = self.store.read(cx).device.as_ref().map(|d| d.label.clone()).unwrap_or_else(|| "…".into());
        card("SETTINGS".into(), cx)
            .child(line("Sorter", sorter.map(|s| s.name.clone()).unwrap_or_else(|| "—".into()), cx))
            .child(line("Part", part, cx))
            .child(line("Probe", PROBES.get(probe).map_or("—", |p| p.1).to_string(), cx))
            .child(line(
                "Reads",
                if sorter.is_some_and(|s| !s.raw_input) { "processed view" } else { "raw recording" },
                cx,
            ))
            .child(line(
                "Changed",
                if changed.is_empty() {
                    "defaults".to_string()
                } else {
                    format!("{} of {}", changed.len(), self.inputs.len())
                },
                cx,
            ))
            .children(changed.iter().take(6).map(|(n, v)| {
                div()
                    .pl(px(92.))
                    .text_xs()
                    .truncate()
                    .font_family(kitchen_ui::theme::fonts::MONO)
                    .child(format!("{n} = {v}"))
            }))
            .child(line("Runtime", device, cx))
            .into_any_element()
    }
}
