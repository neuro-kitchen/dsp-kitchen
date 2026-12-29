//! Devices & Watchdog Monitor screen: Source Engine fleet telemetry and reconnect Catch-Up notice.

use gpui_kit::{Context, IntoElement, ParentElement, Styled, div, px};

use super::{LiveApp, Tokens};

pub fn render_devices(app: &LiveApp, t: Tokens, _cx: &mut Context<LiveApp>) -> impl IntoElement {
    let tel = &app.telemetry;

    let stat = |label: &'static str, value: String| {
        div()
            .flex_1()
            .p(px(10.))
            .rounded(px(6.))
            .bg(t.panel)
            .border_1()
            .border_color(t.border)
            .flex()
            .flex_col()
            .gap(px(2.))
            .child(div().text_xs().text_color(t.text_muted).child(label))
            .child(div().text_sm().text_color(t.text).child(value))
    };

    let mut body = div()
        .size_full()
        .bg(t.panel)
        .border_1()
        .border_color(t.border)
        .rounded(px(8.))
        .p(px(20.))
        .flex()
        .flex_col()
        .gap(px(14.))
        .child(div().text_sm().text_color(t.text).child("Source Engine Fleet & Watchdog Monitor"));

    if let Some(notice) = &tel.catchup_notice {
        body = body.child(
            div()
                .p(px(10.))
                .rounded(px(6.))
                .bg(t.raised)
                .border_1()
                .border_color(t.success)
                .text_xs()
                .text_color(t.success)
                .child(format!("Catch-Up Summary: {notice}")),
        );
    }

    body.child(
        div()
            .p(px(14.))
            .rounded(px(8.))
            .bg(t.raised)
            .border_1()
            .border_color(t.border)
            .flex()
            .flex_col()
            .gap(px(10.))
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(div().text_sm().child(format!("{} ({})", tel.device_name, tel.endpoint)))
                    .child(
                        div()
                            .text_xs()
                            .text_color(if tel.connected { t.success } else { t.warning })
                            .child(if tel.connected { tel.lifecycle.label() } else { "Disconnected" }),
                    ),
            )
            .child(
                div()
                    .flex()
                    .gap(px(8.))
                    .child(stat("Ingest Rate", format!("{:.1} kHz", tel.sample_rate_hz / 1000.0)))
                    .child(stat("Lost Samples", tel.lost_samples.to_string()))
                    .child(stat("Frames Dropped", tel.frames_dropped.to_string()))
                    .child(stat(
                        "Block Latency (med/max)",
                        format!("{}/{} us", tel.latency_med_us, tel.latency_max_us),
                    )),
            ),
    )
}
