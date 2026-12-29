//! The Channels tab: the channel's unit cards (waveform mean ± sd, ISI, spikes) and its
//! clusters.

use super::*;

/// `value` with `decimals`; an en dash when it is unknown.
fn known(value: f64, decimals: usize) -> String {
    if value.is_finite() { format!("{value:.decimals$}") } else { "–".into() }
}

impl SortingWorkspace {
    pub(in crate::spikes::sort) fn units(
        &self,
        sorting: &SortingData,
        cx: &mut Context<Self>,
    ) -> impl IntoElement + use<> {
        let t = cx.theme();
        let (muted, border, bg) = (t.muted_foreground, t.border, t.background);
        let palette = self.store.read(cx).palette();
        let channel = self.channel;
        let n_units = channel.map_or(0, |c| Self::channel_units(sorting, c).len());
        let cards = self.cards.iter().map(|(u, image)| {
            let info = &sorting.units[*u].info;
            v_flex()
                .w(px(CARD_W))
                .flex_none()
                .rounded_md()
                .border_1()
                .border_color(border)
                .bg(bg)
                .overflow_hidden()
                .child(
                    h_flex()
                        .h(px(24.))
                        .px_2()
                        .gap_1p5()
                        .child(div().size(px(8.)).rounded_full().bg(color(palette.instance(*u as u64))))
                        .child(
                            div().text_xs().font_weight(FontWeight::SEMIBOLD).child(format!("Unit {}", info.unit_id)),
                        )
                        .child(div().flex_1())
                        .child(div().text_xs().text_color(muted).child(info.quality_label.clone())),
                )
                .child(img(image.clone()).w(px(CARD_W)).h(px(CARD_IMG_H)))
                .child(h_flex().h(px(22.)).px_2().text_xs().text_color(muted).child(format!(
                    "spikes {} · {} Hz · SNR {}",
                    info.num_spikes,
                    known(info.firing_rate_hz, 2),
                    known(info.snr as f64, 1)
                )))
        });
        let title = match channel {
            Some(c) => format!(
                "Channel {c} · {n_units} unit{}{}",
                if n_units == 1 { "" } else { "s" },
                if n_units > MAX_CARDS { format!(" (largest {MAX_CARDS} shown)") } else { String::new() }
            ),
            None => "Pick a channel on the right".to_string(),
        };
        v_flex()
            .id("sorting-units")
            .flex_1()
            .min_w_0()
            .h_full()
            .overflow_y_scroll()
            .p_3()
            .gap_3()
            .child(
                h_flex()
                    .gap_2()
                    .child(div().text_sm().font_weight(FontWeight::SEMIBOLD).child(title))
                    .when(self.computing, |d| d.child(div().text_xs().text_color(muted).child("Reading spikes…"))),
            )
            .child(h_flex().flex_wrap().gap_2().children(cards))
            .child(
                v_flex()
                    .gap_1()
                    .child(
                        div()
                            .text_xs()
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(muted)
                            .child("CLUSTERS · PC1 × PC2 of the channel's spikes (unsorted grey)"),
                    )
                    .child(match &self.clusters {
                        Some(i) => img(i.clone()).w(px(480.)).h(px(360.)).rounded_md().into_any_element(),
                        None => div().h(px(120.)).text_xs().text_color(muted).child("—").into_any_element(),
                    }),
            )
    }
}
