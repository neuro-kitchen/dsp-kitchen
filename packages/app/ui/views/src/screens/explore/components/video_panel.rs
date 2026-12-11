//! A video of the open recording in Explore: kitchen-views' `VideoView` on the Explore clock,
//! which follows the app's playhead ([`VideoClock`]). The frame shown at a time is the last one
//! taken at or before it (frames hold between them; the traces are finer than the video).
//!
//! The video and the recording match for now (alignment = identity); see plan 74.

use std::path::PathBuf;

use gpui_kit::base::dock::{Panel as BasePanel, PanelEvent};
use gpui_kit::component::dock::Panel;
use gpui_kit::component::{ActiveTheme as _, v_flex};
use gpui_kit::{
    AnyElement, App, AppContext as _, Context, Entity, EventEmitter, FocusHandle, Focusable, InteractiveElement as _,
    IntoElement, ParentElement as _, Render, Styled as _, Subscription, Window, div,
};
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
}

impl VideoPanel {
    pub fn new(path: PathBuf, clock: Entity<Clock>, cx: &mut Context<Self>) -> Self {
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
                        p.view = Some(cx.new(|cx| VideoView::new(source, clock.clone(), Alignment::identity(), cx)))
                    }
                    Err(e) => p.note = format!("Could not read this video: {e}"),
                }
                cx.notify();
            });
        })
        .detach();
        Self { note: format!("Reading {}…", file_label(&path)), path, view: None, focus: cx.focus_handle() }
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
        v_flex().id("video-panel").size_full().child(body)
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
