//! Session setup screen: Engine project folder, raw store `dtype`, `.bin -> .zarr` finalization
//! policy, live rolling `.bin` buffer size calculator, and connected Source Engine summary.

use dspk_ops::base::SampleFormat;
use gpui_kit::{Context, InteractiveElement, IntoElement, ParentElement, StatefulInteractiveElement, Styled, div, px};

use super::{LiveApp, Tokens};
use crate::state::{ActiveView, LiveLifecycle};

pub fn render_session(app: &LiveApp, t: Tokens, cx: &mut Context<LiveApp>) -> impl IntoElement {
    let locked = app.telemetry.lifecycle == LiveLifecycle::Recording;
    let budget = app.state.budget();

    let dtype_pill = |id: &'static str, label: &'static str, fmt: SampleFormat| {
        let active = app.state.store_dtype == fmt;
        div()
            .id(id)
            .px(px(8.))
            .h(px(24.))
            .rounded(px(4.))
            .flex()
            .items_center()
            .text_xs()
            .cursor_pointer()
            .bg(if active { t.accent } else { t.control })
            .text_color(if active { t.on_accent } else { t.text })
            .on_click(cx.listener(move |this, _, _, cx| {
                if this.telemetry.lifecycle != LiveLifecycle::Recording {
                    this.state.store_dtype = fmt;
                    cx.notify();
                }
            }))
            .child(label)
    };

    let ring_pill = |id: &'static str, label: &'static str, secs: f64| {
        let active = (app.state.ring_capacity_sec - secs).abs() < 0.5;
        div()
            .id(id)
            .px(px(8.))
            .h(px(24.))
            .rounded(px(4.))
            .flex()
            .items_center()
            .text_xs()
            .cursor_pointer()
            .bg(if active { t.accent } else { t.control })
            .text_color(if active { t.on_accent } else { t.text })
            .on_click(cx.listener(move |this, _, _, cx| {
                this.state.ring_capacity_sec = secs;
                cx.notify();
            }))
            .child(label)
    };

    div()
        .size_full()
        .bg(t.panel)
        .border_1()
        .border_color(t.border)
        .rounded(px(8.))
        .p(px(20.))
        .flex()
        .flex_col()
        .gap(px(16.))
        .child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .child(div().text_sm().text_color(t.text).child("Session Definition & Storage"))
                .child(div().text_xs().text_color(if locked { t.danger } else { t.text_muted }).child(if locked {
                    "Recording · project & dtype locked"
                } else {
                    "Editable in Idle / Preview"
                })),
        )
        .child(
            div()
                .p(px(12.))
                .rounded(px(8.))
                .bg(t.raised)
                .border_1()
                .border_color(t.border)
                .flex()
                .flex_col()
                .gap(px(8.))
                .child(div().text_xs().text_color(t.text_muted).child("PROJECT & RECORDING (ENGINE-SIDE STORE)"))
                .child(div().text_xs().child(format!("Project folder: {}", app.state.project_dir)))
                .child(div().text_xs().child(format!("Session label: {}", app.state.session_label)))
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(8.))
                        .child(div().text_xs().text_color(t.text_muted).child("Raw store dtype:"))
                        .child(dtype_pill("dt-i16", "int16", SampleFormat::I16))
                        .child(dtype_pill("dt-i32", "int32", SampleFormat::I32))
                        .child(dtype_pill("dt-f32", "f32", SampleFormat::F32))
                        .child(dtype_pill("dt-f64", "f64", SampleFormat::F64)),
                )
                .child(
                    div()
                        .id("toggle-del-bin")
                        .text_xs()
                        .text_color(t.text)
                        .cursor_pointer()
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.state.delete_bin_after_zarr = !this.state.delete_bin_after_zarr;
                            cx.notify();
                        }))
                        .child(format!(
                            "[{}] Delete raw.bin after verified compressed raw.zarr conversion",
                            if app.state.delete_bin_after_zarr { "x" } else { " " }
                        )),
                ),
        )
        .child(
            div()
                .p(px(12.))
                .rounded(px(8.))
                .bg(t.raised)
                .border_1()
                .border_color(t.border)
                .flex()
                .flex_col()
                .gap(px(10.))
                .child(
                    div()
                        .text_xs()
                        .text_color(t.text_muted)
                        .child("ROLLING BUFFER (UI SCRUB & OFFLINE OPS · MMAP .BIN)"),
                )
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(6.))
                        .child(div().text_xs().text_color(t.text_muted).child("Duration:"))
                        .child(ring_pill("ring-15", "15 s", 15.0))
                        .child(ring_pill("ring-30", "30 s", 30.0))
                        .child(ring_pill("ring-60", "60 s", 60.0))
                        .child(ring_pill("ring-180", "3 min", 180.0))
                        .child(ring_pill("ring-300", "5 min", 300.0)),
                )
                .child(
                    div()
                        .flex()
                        .gap(px(16.))
                        .child(div().text_xs().child(format!("Rolling .bin size: {:.1} MB", budget.rolling_bin_mb)))
                        .child(
                            div().text_xs().child(format!("Min/Max pyramid: {:.1} MB (O(1) evict)", budget.pyramid_mb)),
                        )
                        .child(div().text_xs().child(format!(
                            "Est. recording: {:.2} GB/hr raw (~{:.2} GB/hr .zarr)",
                            budget.raw_gb_per_hour, budget.zarr_gb_per_hour
                        ))),
                ),
        )
        .child(
            div()
                .p(px(12.))
                .rounded(px(8.))
                .bg(t.raised)
                .border_1()
                .border_color(t.border)
                .flex()
                .items_center()
                .justify_between()
                .child(
                    div()
                        .text_xs()
                        .child(format!("Connected Engine: {} ({})", app.telemetry.device_name, app.telemetry.endpoint)),
                )
                .child(
                    div()
                        .id("go-devices")
                        .px(px(10.))
                        .h(px(24.))
                        .rounded(px(6.))
                        .bg(t.control)
                        .border_1()
                        .border_color(t.border)
                        .flex()
                        .items_center()
                        .text_xs()
                        .cursor_pointer()
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.state.active_view = ActiveView::Devices;
                            cx.notify();
                        }))
                        .child("Manage in Devices ->"),
                ),
        )
}
