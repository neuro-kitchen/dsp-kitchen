//! GPUI views for `dspk-live`, implementing the approved Plan 1 design language (`tokens.css`
//! neutrals, Lime `dspk` accent, `Session | Live | Devices` views, global `Scroll | Sweep`,
//! `Processed | Raw`, and `-> Follow live`).

mod devices;
mod live;
mod session;

use std::time::Duration;

use gpui_kit::{
    AppContext as _, Context, Entity, InteractiveElement, IntoElement, ParentElement, Render, Rgba,
    StatefulInteractiveElement, Styled, Window, div, px, rgb,
};
use kitchen_views::{Alignment, Clock, FrameView, SelectionModel, VideoView};

use crate::client::{LiveBridge, LiveCommand, LiveTelemetry};
use crate::state::{ActiveView, DisplayMode, LiveAppState, LiveLifecycle};
use crate::video_bridge::LiveVideoSource;

/// Exact design tokens from `knowledge/app-design/tokens.css`.
#[derive(Clone, Copy)]
pub struct Tokens {
    pub chrome: Rgba,
    pub panel: Rgba,
    pub raised: Rgba,
    pub control: Rgba,
    pub hover: Rgba,
    pub border: Rgba,
    pub canvas: Rgba,
    pub text: Rgba,
    pub text_muted: Rgba,
    pub accent: Rgba,
    pub on_accent: Rgba,
    pub accent_mark: Rgba,
    pub danger: Rgba,
    pub success: Rgba,
    pub warning: Rgba,
    pub info: Rgba,
}

impl Tokens {
    pub fn for_theme(dark: bool) -> Self {
        if dark {
            Self {
                chrome: rgb(0x16181b),
                panel: rgb(0x1d1f23),
                raised: rgb(0x24272b),
                control: rgb(0x2c2f34),
                hover: rgb(0x363a40),
                border: rgb(0x33373d),
                canvas: rgb(0x0e0f11),
                text: rgb(0xe8eaed),
                text_muted: rgb(0xa9aeb6),
                accent: rgb(0xc6f26b),
                on_accent: rgb(0x0a0e17),
                accent_mark: rgb(0xc6f26b),
                danger: rgb(0xff8577),
                success: rgb(0x46b583),
                warning: rgb(0xe8a838),
                info: rgb(0x7fa8ff),
            }
        } else {
            Self {
                chrome: rgb(0xe9ebee),
                panel: rgb(0xf6f7f9),
                raised: rgb(0xffffff),
                control: rgb(0xe4e7eb),
                hover: rgb(0xd8dce1),
                border: rgb(0xc9ced5),
                canvas: rgb(0xffffff),
                text: rgb(0x16191d),
                text_muted: rgb(0x4f5660),
                accent: rgb(0xc6f26b),
                on_accent: rgb(0x0a0e17),
                accent_mark: rgb(0x3f6212),
                danger: rgb(0xc22f22),
                success: rgb(0x1b7448),
                warning: rgb(0x8a5a00),
                info: rgb(0x2f5fb3),
            }
        }
    }
}

/// Root GPUI entity for `dspk-live`.
pub struct LiveApp {
    pub state: LiveAppState,
    pub bridge: LiveBridge,
    pub telemetry: LiveTelemetry,
    pub clock: Entity<Clock>,
    pub selection: Entity<SelectionModel>,
    pub frame_view: Entity<FrameView>,
}

impl LiveApp {
    pub fn new(bridge: LiveBridge, cx: &mut Context<Self>) -> Self {
        let clock = cx.new(|_| Clock::default());
        let selection = cx.new(|_| SelectionModel::new());
        let vsource = Box::new(LiveVideoSource::new(bridge.video_ring(), 400, 450, 119.0));
        let video_view = cx.new(|cx| VideoView::new(vsource, clock.clone(), Alignment::identity(), cx));
        let frame_view = cx.new(|cx| FrameView::new(video_view, selection.clone(), None, cx));

        // Periodic refresh (~30 fps) of live telemetry, Traces ring, and FrameView clock
        cx.spawn(async move |this, cx| {
            loop {
                cx.background_executor().timer(Duration::from_millis(33)).await;
                let keep = this.update(cx, |app, cx| {
                    app.telemetry = app.bridge.snapshot();
                    if app.telemetry.sample_rate_hz > 0.0 {
                        app.state.sample_rate_hz = app.telemetry.sample_rate_hz;
                        app.state.channels_total = app.telemetry.channels.min(32).max(1);
                        app.state.live_head_sec = app.telemetry.head_sample as f64 / app.telemetry.sample_rate_hz;
                        if app.state.following {
                            app.state.view_head_sec = app.state.live_head_sec;
                        }
                    }
                    let v_time = {
                        let vr = app.bridge.video_ring();
                        let g = vr.lock().unwrap_or_else(|e| e.into_inner());
                        (g.decoded_count > 0).then_some(g.latest_time_sec)
                    };
                    if let Some(t_sec) = v_time {
                        app.clock.update(cx, |c, cx| c.seek(t_sec, cx));
                    }
                    cx.notify();
                });
                if keep.is_err() {
                    break;
                }
            }
        })
        .detach();

        let telemetry = bridge.snapshot();
        Self { state: LiveAppState::default(), bridge, telemetry, clock, selection, frame_view }
    }

    fn render_titlebar(&self, t: Tokens, cx: &mut Context<Self>) -> impl IntoElement {
        let view = self.state.active_view;
        let tab = |id: &'static str, label: &'static str, target: ActiveView| {
            let active = view == target;
            div()
                .id(id)
                .px(px(10.))
                .h(px(24.))
                .rounded(px(6.))
                .flex()
                .items_center()
                .text_xs()
                .cursor_pointer()
                .bg(if active { t.control } else { t.chrome })
                .text_color(if active { t.text } else { t.text_muted })
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.state.active_view = target;
                    cx.notify();
                }))
                .child(label)
        };

        let conn_col = if self.telemetry.connected { t.success } else { t.warning };
        let summary = format!(
            "{} · {} ch · {:.1} kHz · {}",
            self.telemetry.device_name,
            self.state.channels_total,
            self.state.sample_rate_hz / 1000.0,
            self.state.store_dtype.name()
        );

        div()
            .h(px(36.))
            .px(px(10.))
            .bg(t.chrome)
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
                    .child(div().text_sm().text_color(t.accent_mark).child("dsp-kitchen live"))
                    .child(div().w(px(1.)).h(px(16.)).bg(t.border))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(2.))
                            .child(tab("tab-session", "Session", ActiveView::Session))
                            .child(tab("tab-live", "Live", ActiveView::Live))
                            .child(tab("tab-devices", "Devices", ActiveView::Devices)),
                    ),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(8.))
                    .child(div().text_xs().text_color(t.text_muted).child(summary))
                    .child(
                        div()
                            .id("conn-chip")
                            .px(px(8.))
                            .h(px(24.))
                            .rounded(px(6.))
                            .bg(t.panel)
                            .border_1()
                            .border_color(t.border)
                            .flex()
                            .items_center()
                            .gap(px(6.))
                            .text_xs()
                            .text_color(t.text)
                            .cursor_pointer()
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.state.active_view = ActiveView::Devices;
                                cx.notify();
                            }))
                            .child(div().w(px(7.)).h(px(7.)).rounded(px(4.)).bg(conn_col))
                            .child(if self.telemetry.connected {
                                format!("director: {}", self.telemetry.director)
                            } else {
                                "Disconnected".into()
                            }),
                    )
                    .child(
                        div()
                            .id("theme-toggle")
                            .px(px(8.))
                            .h(px(24.))
                            .rounded(px(6.))
                            .bg(t.control)
                            .border_1()
                            .border_color(t.border)
                            .flex()
                            .items_center()
                            .text_xs()
                            .text_color(t.text)
                            .cursor_pointer()
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.state.dark_theme = !this.state.dark_theme;
                                cx.notify();
                            }))
                            .child(if self.state.dark_theme { "Light" } else { "Dark" }),
                    ),
            )
    }

    fn render_menu_row(&self, t: Tokens, cx: &mut Context<Self>) -> impl IntoElement {
        let lc = self.telemetry.lifecycle;
        let state_col = match lc {
            LiveLifecycle::Idle => t.text_muted,
            LiveLifecycle::Preview => t.warning,
            LiveLifecycle::Recording | LiveLifecycle::Faulted => t.danger,
            LiveLifecycle::Finalizing => t.info,
        };
        let label = self.state.session_label.clone();
        let label_rec = label.clone();

        let mode_btn = |id: &'static str, text: &'static str, mode: DisplayMode| {
            let active = self.state.display_mode == mode;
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
                    this.state.display_mode = mode;
                    cx.notify();
                }))
                .child(text)
        };

        let follow_text = if self.state.following {
            "Following live".to_string()
        } else {
            format!("-> Follow live (-{:.1} s)", self.state.behind_live_sec())
        };

        div()
            .h(px(32.))
            .px(px(10.))
            .bg(t.chrome)
            .border_b_1()
            .border_color(t.border)
            .flex()
            .items_center()
            .justify_between()
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(6.))
                    .child(
                        div()
                            .px(px(8.))
                            .h(px(22.))
                            .rounded(px(4.))
                            .bg(t.panel)
                            .border_1()
                            .border_color(state_col)
                            .flex()
                            .items_center()
                            .text_xs()
                            .text_color(state_col)
                            .child(lc.label()),
                    )
                    .child(
                        div()
                            .id("btn-preview")
                            .px(px(9.))
                            .h(px(24.))
                            .rounded(px(6.))
                            .bg(t.control)
                            .border_1()
                            .border_color(t.border)
                            .flex()
                            .items_center()
                            .text_xs()
                            .text_color(t.text)
                            .cursor_pointer()
                            .on_click(cx.listener(move |this, _, _, _| {
                                this.bridge.send(LiveCommand::StartPreview { label: label.clone() });
                            }))
                            .child("Preview"),
                    )
                    .child(
                        div()
                            .id("btn-record")
                            .px(px(9.))
                            .h(px(24.))
                            .rounded(px(6.))
                            .bg(t.control)
                            .border_1()
                            .border_color(t.danger)
                            .flex()
                            .items_center()
                            .text_xs()
                            .text_color(t.danger)
                            .cursor_pointer()
                            .on_click(cx.listener(move |this, _, _, _| {
                                this.bridge.send(LiveCommand::StartRecording { label: label_rec.clone() });
                            }))
                            .child("Record"),
                    )
                    .child(
                        div()
                            .id("btn-stop")
                            .px(px(9.))
                            .h(px(24.))
                            .rounded(px(6.))
                            .bg(t.control)
                            .border_1()
                            .border_color(t.border)
                            .flex()
                            .items_center()
                            .text_xs()
                            .text_color(t.text)
                            .cursor_pointer()
                            .on_click(cx.listener(|this, _, _, _| {
                                this.bridge.send(LiveCommand::Stop);
                            }))
                            .child("Stop"),
                    )
                    .child(
                        div()
                            .id("btn-mark")
                            .px(px(9.))
                            .h(px(24.))
                            .rounded(px(6.))
                            .bg(t.control)
                            .border_1()
                            .border_color(t.border)
                            .flex()
                            .items_center()
                            .text_xs()
                            .text_color(t.text_muted)
                            .cursor_pointer()
                            .on_click(cx.listener(|this, _, _, _| {
                                this.bridge.send(LiveCommand::Mark { label: "mark".into() });
                            }))
                            .child("Mark"),
                    ),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(8.))
                    .child(
                        div()
                            .text_xs()
                            .text_color(t.text_muted)
                            .child(format!("Window: {} (wheel zooms)", self.state.format_window())),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(2.))
                            .child(mode_btn("mode-scroll", "Scroll", DisplayMode::Scroll))
                            .child(mode_btn("mode-sweep", "Sweep", DisplayMode::Sweep)),
                    )
                    .child(
                        div()
                            .id("btn-follow-live")
                            .px(px(10.))
                            .h(px(24.))
                            .rounded(px(6.))
                            .flex()
                            .items_center()
                            .text_xs()
                            .cursor_pointer()
                            .bg(if self.state.following { t.control } else { t.accent })
                            .text_color(if self.state.following { t.text } else { t.on_accent })
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.state.follow_live();
                                cx.notify();
                            }))
                            .child(follow_text),
                    ),
            )
    }

    fn render_statusbar(&self, t: Tokens) -> impl IntoElement {
        let left = if let Some(err) = &self.telemetry.last_error {
            format!("Error: {err}")
        } else if !self.telemetry.recording_path.is_empty() {
            format!("{} · {}", self.telemetry.lifecycle.label(), self.telemetry.recording_path)
        } else {
            format!("{} · head sample {}", self.telemetry.lifecycle.label(), self.telemetry.head_sample)
        };
        let right = format!(
            "Window {} · {:.1} kHz · {} lost · {} dropped · {}/{} us",
            self.state.format_window(),
            self.state.sample_rate_hz / 1000.0,
            self.telemetry.lost_samples,
            self.telemetry.frames_dropped,
            self.telemetry.latency_med_us,
            self.telemetry.latency_max_us
        );
        div()
            .h(px(24.))
            .px(px(10.))
            .bg(t.chrome)
            .border_t_1()
            .border_color(t.border)
            .flex()
            .items_center()
            .justify_between()
            .text_xs()
            .text_color(if self.telemetry.last_error.is_some() { t.danger } else { t.text_muted })
            .child(left)
            .child(div().text_color(t.text_muted).child(right))
    }
}

impl Render for LiveApp {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let t = Tokens::for_theme(self.state.dark_theme);
        let body = match self.state.active_view {
            ActiveView::Session => session::render_session(self, t, cx).into_any_element(),
            ActiveView::Live => live::render_live(self, t, cx).into_any_element(),
            ActiveView::Devices => devices::render_devices(self, t, cx).into_any_element(),
        };

        div()
            .size_full()
            .bg(t.chrome)
            .text_color(t.text)
            .flex()
            .flex_col()
            .child(self.render_titlebar(t, cx))
            .child(self.render_menu_row(t, cx))
            .child(div().flex_1().min_h_0().p(px(4.)).flex().child(body))
            .child(self.render_statusbar(t))
    }
}
