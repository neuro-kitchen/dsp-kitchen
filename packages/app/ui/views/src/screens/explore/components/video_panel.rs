//! A video of the open recording in Explore: kitchen-views' `VideoView` on the Explore clock,
//! which follows the app's playhead ([`VideoClock`]). The frame shown at a time is the last one
//! taken at or before it (frames hold between them; the traces are finer than the video).
//!
//! The video and the recording match for now (alignment = identity); see plan 74.
//!
//! The panel's settings button shows how the picture is shown beside it (kitchen-views'
//! [`display_settings`]: fit, zoom, turn, levels); the session keeps it per video.

use std::path::PathBuf;

use gpui_kit::base::dock::{Panel as BasePanel, PanelEvent};
use gpui_kit::component::dock::Panel;
use gpui_kit::component::{ActiveTheme as _, h_flex, v_flex};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::{
    AnyElement, App, AppContext as _, Context, Entity, EventEmitter, FocusHandle, Focusable, InteractiveElement as _,
    IntoElement, ParentElement as _, Render, StatefulInteractiveElement as _, Styled as _, Subscription, Window, div,
    px,
};
use kitchen_views::video_view::{VideoDisplay, VideoViewEvent, display_settings};
use kitchen_views::{Alignment, Clock, VideoView};

use crate::data::store::{AppEvent, Store, file_label};

/// Explore's clock for its videos: kitchen-views' [`Clock`], moved to the app's playhead whenever
/// it changes. The app's playhead stays the one that plays; the videos follow it.
pub struct VideoClock {
    pub clock: Entity<Clock>,
    _sub: Subscription,
}

impl VideoClock {
    pub fn new(store: &Entity<Store>, cx: &mut App) -> Self {
        let clock = cx.new(|_| Clock::new());
        let follow = |store: &Entity<Store>, clock: &Entity<Clock>, cx: &mut App| {
            let (t, total, playing, speed) = {
                let s = store.read(cx);
                let tl = &s.timeline;
                (tl.current_time_sec, tl.total_duration_sec, tl.is_playing, tl.playback_speed)
            };
            clock.update(cx, |c, cx| {
                // The recording's span at least (a video extends it with its own)
                let (a, b) = c.range().unwrap_or((0.0, total));
                c.set_range(a.min(0.0), b.max(total), cx);
                c.seek(t, cx);
                // Playing: the videos decode ahead instead of waiting for the cursor to rest
                c.follow_playback(playing, speed, cx);
            });
        };
        follow(store, &clock, cx);
        let c = clock.clone();
        let sub = cx.subscribe(store, move |store, e: &AppEvent, cx| {
            if matches!(e, AppEvent::PlaybackChanged | AppEvent::WindowMoved | AppEvent::RecordingChanged) {
                follow(&store, &c, cx);
            }
        });
        Self { clock, _sub: sub }
    }
}

/// One video in Explore's dock: opened off the UI thread; until then (or when it cannot be read)
/// a line saying so.
pub struct VideoPanel {
    pub path: PathBuf,
    view: Option<Entity<VideoView>>,
    note: String,
    focus: FocusHandle,
    store: Entity<Store>,
    /// The display settings are shown beside the picture.
    settings: bool,
    _display: Option<Subscription>,
}

/// Width of the display settings beside the picture (px).
const SETTINGS_W: f32 = 300.;

impl VideoPanel {
    pub fn new(path: PathBuf, clock: Entity<Clock>, store: Entity<Store>, cx: &mut Context<Self>) -> Self {
        let open = cx.background_spawn({
            let path = path.clone();
            async move { kitchen_views::video::open(&path, None).map_err(|e| e.to_string()) }
        });
        cx.spawn(async move |this, cx| {
            let opened = open.await;
            let _ = this.update(cx, |p, cx| {
                match opened {
                    // Matching recordings: the video's clock is the recording's
                    Ok(source) => {
                        let view = cx.new(|cx| VideoView::new(source, clock.clone(), Alignment::identity(), cx));
                        // As it was last shown in this session; changes are kept with it
                        let kept = p.store.read(cx).video_display(&p.path);
                        if let Some(d) = kept.and_then(|v| serde_json::from_value::<VideoDisplay>(v).ok()) {
                            view.update(cx, |v, cx| v.set_display(d, cx));
                        }
                        let (store, path) = (p.store.clone(), p.path.clone());
                        p._display = Some(cx.subscribe(&view, move |_, _, e: &VideoViewEvent, cx| {
                            let VideoViewEvent::DisplayChanged(d) = e;
                            if let Ok(v) = serde_json::to_value(d) {
                                store.update(cx, |s, _| s.set_video_display(&path, v));
                            }
                        }));
                        p.view = Some(view);
                    }
                    Err(e) => p.note = format!("Could not read this video: {e}"),
                }
                cx.notify();
            });
        })
        .detach();
        Self {
            note: format!("Reading {}…", file_label(&path)),
            path,
            view: None,
            focus: cx.focus_handle(),
            store,
            settings: false,
            _display: None,
        }
    }
}

impl Render for VideoPanel {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let body: AnyElement = match &self.view {
            Some(v) => v.clone().into_any_element(),
            None => div()
                .p_3()
                .text_sm()
                .text_color(cx.theme().muted_foreground)
                .child(self.note.clone())
                .into_any_element(),
        };
        let toggle = self.view.as_ref().map(|_| {
            let on = self.settings;
            crate::ui::widgets::icon_button(
                "video-settings",
                gpui_kit::assets::IconName::SlidersHorizontal,
                if on { "Hide display settings" } else { "Display settings" },
            )
            .on_click(cx.listener(|p, _, _, cx| {
                p.settings = !p.settings;
                cx.notify();
            }))
        });
        let settings = self.view.as_ref().filter(|_| self.settings).map(|v| {
            v_flex()
                .id("video-display-settings")
                .flex_none()
                .w(px(SETTINGS_W))
                .h_full()
                .overflow_y_scroll()
                .border_l_1()
                .border_color(cx.theme().border)
                .bg(cx.theme().background)
                .child(display_settings(v, cx))
        });
        h_flex()
            .id("video-panel")
            .size_full()
            .child(
                div()
                    .relative()
                    .flex_1()
                    .min_w_0()
                    .h_full()
                    .child(body)
                    .children(toggle.map(|t| div().absolute().top(px(4.)).right(px(4.)).child(t))),
            )
            .when_some(settings, |d, s| d.child(s))
    }
}

impl EventEmitter<PanelEvent> for VideoPanel {}

impl Focusable for VideoPanel {
    fn focus_handle(&self, _: &App) -> FocusHandle {
        self.focus.clone()
    }
}

impl BasePanel for VideoPanel {
    fn panel_name(&self) -> &'static str {
        "dspk-app.video"
    }
}

impl Panel for VideoPanel {
    fn title(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        file_label(&self.path)
    }
}
