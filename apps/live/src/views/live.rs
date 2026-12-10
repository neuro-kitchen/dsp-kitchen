//! Live workspace screen: Channels drawer, multi-view canvas stack (Traces / Heatmap / Histogram
//! Offline Op) with scroll-wheel window zoom & Processed|Raw selector, Inspector / Processing
//! (Device Online vs Offline Ops) / Revisions right drawer, and full-width bottom Timeline.

use gpui_kit::{
    Context, InteractiveElement, IntoElement, ParentElement, ScrollDelta, StatefulInteractiveElement, Styled, div, img,
    px,
};

use super::{LiveApp, Tokens};
use crate::client::LiveCommand;
use crate::renderer::{render_heatmap_image, render_histogram_image, render_traces_image};
use crate::state::{LiveLifecycle, RightPanel, StreamTapMode};

pub fn render_live(app: &LiveApp, t: Tokens, cx: &mut Context<LiveApp>) -> impl IntoElement {
    let chs = app.state.visible_channels();
    let is_rec = app.telemetry.lifecycle == LiveLifecycle::Recording;

    let tap_btn = |id: &'static str, label: &'static str, mode: StreamTapMode| {
        let active = app.state.stream_tap == mode;
        div()
            .id(id)
            .px(px(8.))
            .h(px(22.))
            .rounded(px(4.))
            .flex()
            .items_center()
            .text_xs()
            .cursor_pointer()
            .bg(if active { t.accent } else { t.control })
            .text_color(if active { t.on_accent } else { t.text_muted })
            .on_click(cx.listener(move |this, _, _, cx| {
                this.state.stream_tap = mode;
                cx.notify();
            }))
            .child(label)
    };

    let rtab_btn = |id: &'static str, label: &'static str, tab: RightPanel| {
        let active = app.state.right_panel == tab;
        div()
            .id(id)
            .px(px(8.))
            .h(px(24.))
            .rounded(px(6.))
            .flex()
            .items_center()
            .text_xs()
            .cursor_pointer()
            .bg(if active { t.control } else { t.panel })
            .text_color(if active { t.text } else { t.text_muted })
            .on_click(cx.listener(move |this, _, _, cx| {
                this.state.right_panel = tab;
                cx.notify();
            }))
            .child(label)
    };

    // Left Pane: Channels
    let mut ch_groups = div().flex().flex_col().gap(px(4.));
    for g in (0..app.state.channels_total).step_by(8) {
        let end = (g + 7).min(app.state.channels_total.saturating_sub(1));
        let active = app.state.ch_start == g;
        ch_groups = ch_groups.child(
            div()
                .id(("ch-grp", g))
                .px(px(8.))
                .h(px(24.))
                .rounded(px(4.))
                .flex()
                .items_center()
                .justify_between()
                .text_xs()
                .cursor_pointer()
                .bg(if active { t.control } else { t.panel })
                .text_color(if active { t.accent_mark } else { t.text })
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.state.ch_start = g;
                    cx.notify();
                }))
                .child(format!("> {g}-{end}"))
                .child(div().text_color(t.text_muted).child("8/8")),
        );
    }

    let left_pane = div()
        .w(px(210.))
        .h_full()
        .bg(t.panel)
        .border_1()
        .border_color(t.border)
        .rounded(px(8.))
        .p(px(10.))
        .flex()
        .flex_col()
        .gap(px(8.))
        .child(
            div()
                .text_xs()
                .text_color(t.text_muted)
                .child(format!("CHANNELS  {} / {}", chs.len(), app.state.channels_total)),
        )
        .child(ch_groups);

    // Center Pane: Multi-View Stack (scroll wheel zooms window length!)
    let (traces_img, heatmap_img, hist_img) = {
        let ring = app.bridge.ring();
        let guard = ring.lock().unwrap_or_else(|e| e.into_inner());
        let head = guard.head_sample();
        let win_samples = ((app.state.window_sec * app.state.sample_rate_hz).round() as u64).max(16);
        let end = ((app.state.view_head_sec * app.state.sample_rate_hz).round() as u64).min(head);
        let start = end.saturating_sub(win_samples);
        let width = 640usize;
        let binmax = guard.query_binmax(&chs, start..end, width);
        let sweep_frac = ((app.state.view_head_sec % app.state.window_sec) / app.state.window_sec) as f32;
        let t_img = render_traces_image(
            &binmax,
            chs.len(),
            width,
            260,
            app.state.gain_mult,
            app.state.dark_theme,
            app.state.display_mode,
            sweep_frac,
            app.state.offline_ops,
        );
        let h_img = if app.state.show_heatmap {
            render_heatmap_image(&binmax, chs.len(), width, 120, app.state.dark_theme, app.state.display_mode, sweep_frac)
        } else {
            None
        };
        let hi_img = if app.state.show_histogram {
            let counts = guard.amplitude_histogram(chs.first().copied().unwrap_or(0), start..end, 28, -110.0, 110.0);
            render_histogram_image(&counts, width, 100, app.state.dark_theme)
        } else {
            None
        };
        (t_img, h_img, hi_img)
    };

    let mut trace_stack = div().flex_1().min_h_0().flex().flex_col().gap(px(2.)).bg(t.canvas);
    if let Some(ti) = traces_img {
        trace_stack = trace_stack.child(div().flex_1().min_h(px(140.)).child(img(ti).size_full()));
    }
    if let Some(hi) = heatmap_img {
        trace_stack = trace_stack.child(
            div()
                .h(px(120.))
                .border_t_1()
                .border_color(t.border)
                .child(img(hi).size_full()),
        );
    }
    if let Some(hist) = hist_img {
        trace_stack = trace_stack.child(
            div()
                .h(px(100.))
                .border_t_1()
                .border_color(t.border)
                .child(img(hist).size_full()),
        );
    }
    // Side-by-side split: Traces stack + imported `kitchen_views::FrameView`
    let mut trace_rows = div().flex_1().min_h_0().flex().flex_row().gap(px(4.)).bg(t.canvas).child(trace_stack);
    if app.state.show_frame {
        trace_rows = trace_rows.child(
            div()
                .w(px(360.))
                .h_full()
                .border_l_1()
                .border_color(t.border)
                .flex()
                .flex_col()
                .child(
                    div()
                        .h(px(24.))
                        .px(px(8.))
                        .bg(t.panel)
                        .border_b_1()
                        .border_color(t.border)
                        .flex()
                        .items_center()
                        .justify_between()
                        .text_xs()
                        .text_color(t.text_muted)
                        .child("Frame · cam0 (kitchen-views)")
                        .child(format!("rx: {}", app.telemetry.video_frames_rx)),
                )
                .child(div().flex_1().min_h_0().child(app.frame_view.clone())),
        );
    }

    let center_pane = div()
        .id("live-center")
        .flex_1()
        .h_full()
        .bg(t.panel)
        .border_1()
        .border_color(t.border)
        .rounded(px(8.))
        .flex()
        .flex_col()
        .on_scroll(cx.listener(|this, ev: &gpui_kit::ScrollEvent, _, cx| {
            let dy = match ev.delta {
                ScrollDelta::Lines(p) => p.y,
                ScrollDelta::Pixels(p) => f32::from(p.y) / 24.0,
            };
            if dy.abs() > 0.01 {
                let factor = if dy < 0.0 { 1.15 } else { 1.0 / 1.15 };
                this.state.zoom_window(factor);
                cx.notify();
            }
        }))
        .child(
            div()
                .h(px(32.))
                .px(px(10.))
                .border_b_1()
                .border_color(t.border)
                .flex()
                .items_center()
                .justify_between()
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(8.))
                        .child(tap_btn("tap-proc", "Processed", StreamTapMode::Processed))
                        .child(tap_btn("tap-raw", "Raw", StreamTapMode::Raw))
                        .child(
                            div()
                                .id("toggle-frame")
                                .px(px(8.))
                                .h(px(22.))
                                .rounded(px(4.))
                                .bg(if app.state.show_frame { t.accent } else { t.control })
                                .text_color(if app.state.show_frame { t.on_accent } else { t.text_muted })
                                .flex()
                                .items_center()
                                .text_xs()
                                .cursor_pointer()
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.state.show_frame = !this.state.show_frame;
                                    cx.notify();
                                }))
                                .child("Frame"),
                        )
                        .child(
                            div()
                                .id("toggle-live-sub")
                                .px(px(8.))
                                .h(px(22.))
                                .rounded(px(4.))
                                .bg(if app.state.live_subscribed { t.success } else { t.control })
                                .text_color(if app.state.live_subscribed { t.on_accent } else { t.text_muted })
                                .flex()
                                .items_center()
                                .text_xs()
                                .cursor_pointer()
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.state.live_subscribed = !this.state.live_subscribed;
                                    this.bridge.send(LiveCommand::ToggleLiveSubscribe {
                                        active: this.state.live_subscribed,
                                    });
                                    cx.notify();
                                }))
                                .child(if app.state.live_subscribed { "Live: ON" } else { "Go Live" }),
                        )
                        .child(
                            div()
                                .id("toggle-hist")
                                .px(px(8.))
                                .h(px(22.))
                                .rounded(px(4.))
                                .bg(if app.state.show_histogram { t.info } else { t.control })
                                .text_color(if app.state.show_histogram { t.on_accent } else { t.text_muted })
                                .flex()
                                .items_center()
                                .text_xs()
                                .cursor_pointer()
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.state.show_histogram = !this.state.show_histogram;
                                    cx.notify();
                                }))
                                .child("+ Histogram (Offline Op)"),
                        ),
                )
                .child(
                    div()
                        .text_xs()
                        .text_color(if app.state.offline_ops.any_active() { t.info } else { t.text_muted })
                        .child(if app.state.offline_ops.any_active() {
                            "Offline Op preview active (local only)"
                        } else {
                            "Scroll wheel zooms window"
                        }),
                ),
        )
        .child(trace_rows);

    // Right Pane: Inspector | Processing | Revisions
    let right_body = match app.state.right_panel {
        RightPanel::Inspector => div()
            .flex()
            .flex_col()
            .gap(px(10.))
            .child(div().text_xs().text_color(t.text_muted).child("CHANNELS & SCALE"))
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(div().text_xs().child(format!(
                        "Ch {}-{} ({} of {})",
                        chs.first().copied().unwrap_or(0),
                        chs.last().copied().unwrap_or(0),
                        chs.len(),
                        app.state.channels_total
                    )))
                    .child(
                        div()
                            .flex()
                            .gap(px(4.))
                            .child(
                                div()
                                    .id("ch-prev")
                                    .px(px(6.))
                                    .bg(t.control)
                                    .rounded(px(4.))
                                    .text_xs()
                                    .cursor_pointer()
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.state.page_channels(-1);
                                        cx.notify();
                                    }))
                                    .child("<"),
                            )
                            .child(
                                div()
                                    .id("ch-next")
                                    .px(px(6.))
                                    .bg(t.control)
                                    .rounded(px(4.))
                                    .text_xs()
                                    .cursor_pointer()
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.state.page_channels(1);
                                        cx.notify();
                                    }))
                                    .child(">"),
                            ),
                    ),
            )
            .child(div().text_xs().child(format!("Window: {}", app.state.format_window())))
            .child(div().text_xs().child(format!("Gain: {:.2}x", app.state.gain_mult)))
            .into_any_element(),

        RightPanel::Processing => div()
            .flex()
            .flex_col()
            .gap(px(10.))
            .child(div().text_xs().text_color(if is_rec { t.danger } else { t.text_muted }).child(if is_rec {
                "TOPOLOGY LOCKED (RECORDING) — SCALARS LIVE"
            } else {
                "DEVICE PIPELINE (ONLINE · CAUSAL)"
            }))
            .child(
                div()
                    .id("btn-deposit-chain")
                    .px(px(10.))
                    .h(px(26.))
                    .rounded(px(6.))
                    .bg(if is_rec { t.control } else { t.accent })
                    .text_color(if is_rec { t.text_muted } else { t.on_accent })
                    .flex()
                    .items_center()
                    .justify_center()
                    .text_xs()
                    .cursor_pointer()
                    .on_click(cx.listener(|this, _, _, _| {
                        if this.telemetry.lifecycle != LiveLifecycle::Recording {
                            this.bridge.send(LiveCommand::DepositDefaultChain);
                        }
                    }))
                    .child("Deposit Causal Chain to Engine"),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(div().text_xs().child(format!("Threshold: {} uV", app.state.threshold_uv)))
                    .child(
                        div()
                            .flex()
                            .gap(px(4.))
                            .child(
                                div()
                                    .id("thr-dec")
                                    .px(px(8.))
                                    .bg(t.control)
                                    .rounded(px(4.))
                                    .text_xs()
                                    .cursor_pointer()
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.state.threshold_uv = (this.state.threshold_uv - 5).max(-120);
                                        this.bridge.send(LiveCommand::SetScalar {
                                            node: "spikes".into(),
                                            param: "level".into(),
                                            value_json: this.state.threshold_uv.to_string(),
                                        });
                                        cx.notify();
                                    }))
                                    .child("-5"),
                            )
                            .child(
                                div()
                                    .id("thr-inc")
                                    .px(px(8.))
                                    .bg(t.control)
                                    .rounded(px(4.))
                                    .text_xs()
                                    .cursor_pointer()
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.state.threshold_uv = (this.state.threshold_uv + 5).min(-20);
                                        this.bridge.send(LiveCommand::SetScalar {
                                            node: "spikes".into(),
                                            param: "level".into(),
                                            value_json: this.state.threshold_uv.to_string(),
                                        });
                                        cx.notify();
                                    }))
                                    .child("+5"),
                            ),
                    ),
            )
            .child(div().h(px(1.)).bg(t.border))
            .child(div().text_xs().text_color(t.info).child("OFFLINE OPS (LOCAL PREVIEW ONLY)"))
            .child(
                div()
                    .id("off-notch")
                    .text_xs()
                    .cursor_pointer()
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.state.offline_ops.notch_60hz = !this.state.offline_ops.notch_60hz;
                        cx.notify();
                    }))
                    .child(format!("[{}] Notch 60 Hz (local)", if app.state.offline_ops.notch_60hz { "x" } else { " " })),
            )
            .child(
                div()
                    .id("off-smooth")
                    .text_xs()
                    .cursor_pointer()
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.state.offline_ops.gaussian_smooth = !this.state.offline_ops.gaussian_smooth;
                        cx.notify();
                    }))
                    .child(format!(
                        "[{}] Gaussian Smooth 0.5 ms (local)",
                        if app.state.offline_ops.gaussian_smooth { "x" } else { " " }
                    )),
            )
            .into_any_element(),

        RightPanel::Revisions => {
            let mut list = div().flex().flex_col().gap(px(6.));
            for line in app.telemetry.revision_log.iter().rev() {
                list = list.child(
                    div()
                        .p(px(8.))
                        .rounded(px(6.))
                        .bg(t.raised)
                        .border_1()
                        .border_color(t.border)
                        .text_xs()
                        .child(line.clone()),
                );
            }
            list.into_any_element()
        }
    };

    let right_pane = div()
        .w(px(290.))
        .h_full()
        .bg(t.panel)
        .border_1()
        .border_color(t.border)
        .rounded(px(8.))
        .flex()
        .flex_col()
        .child(
            div()
                .h(px(32.))
                .px(px(6.))
                .border_b_1()
                .border_color(t.border)
                .flex()
                .items_center()
                .gap(px(4.))
                .child(rtab_btn("rtab-insp", "Inspector", RightPanel::Inspector))
                .child(rtab_btn("rtab-proc", "Processing", RightPanel::Processing))
                .child(rtab_btn("rtab-revs", "Revisions", RightPanel::Revisions)),
        )
        .child(div().flex_1().p(px(10.)).child(right_body));

    // Bottom Full-Width Timeline
    let timeline = div()
        .h(px(46.))
        .px(px(10.))
        .bg(t.panel)
        .border_1()
        .border_color(t.border)
        .rounded(px(8.))
        .flex()
        .items_center()
        .justify_between()
        .child(div().text_xs().text_color(t.text_muted).child(format!(
            "Timeline  view {:.2} s / live {:.2} s  (rolling {:.0} s .bin + Engine raw.bin history)",
            app.state.view_head_sec, app.state.live_head_sec, app.state.ring_capacity_sec
        )))
        .child(
            div()
                .flex()
                .gap(px(6.))
                .child(
                    div()
                        .id("tl-scrub-back")
                        .px(px(8.))
                        .h(px(22.))
                        .rounded(px(4.))
                        .bg(t.control)
                        .flex()
                        .items_center()
                        .text_xs()
                        .cursor_pointer()
                        .on_click(cx.listener(|this, _, _, cx| {
                            let target = (this.state.view_head_sec - this.state.window_sec).max(0.0);
                            let rec = this.telemetry.lifecycle == LiveLifecycle::Recording;
                            this.state.scrub_to(target, rec);
                            cx.notify();
                        }))
                        .child("<- Back"),
                )
                .child(
                    div()
                        .id("tl-follow")
                        .px(px(8.))
                        .h(px(22.))
                        .rounded(px(4.))
                        .bg(if app.state.following { t.control } else { t.accent })
                        .text_color(if app.state.following { t.text } else { t.on_accent })
                        .flex()
                        .items_center()
                        .text_xs()
                        .cursor_pointer()
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.state.follow_live();
                            cx.notify();
                        }))
                        .child("-> Follow live"),
                ),
        );

    div()
        .size_full()
        .flex()
        .flex_col()
        .gap(px(4.))
        .child(div().flex_1().min_h_0().flex().gap(px(4.)).child(left_pane).child(center_pane).child(right_pane))
        .child(timeline)
}
