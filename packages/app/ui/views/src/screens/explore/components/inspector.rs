//! The Inspector, Explore's right panel: what is selected, in one place. A view: its source (the
//! one place to pick it, with what the source is), how it is drawn, its processing chain and its
//! output. A recording's source (clicked under Timeline → Recordings): what it holds. A video
//! (its panel clicked): how its picture is shown.

use std::path::PathBuf;

use gpui_kit::TestSupportExt as _;
use gpui_kit::base::dock::{Panel as BasePanel, PanelEvent};
use gpui_kit::component::button::{Button, ButtonVariants as _};
use gpui_kit::component::dock::Panel;
use gpui_kit::component::{ActiveTheme as _, Sizable as _, v_flex};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::{
    AnyElement, App, AppContext as _, Context, Entity, EventEmitter, FocusHandle, Focusable, FontWeight,
    InteractiveElement as _, IntoElement, ParentElement as _, Render, StatefulInteractiveElement as _, Styled as _,
    Subscription, Window, div,
};

// Videos are read on a computer only (ffmpeg): a page has no video panel to click
#[cfg(not(target_family = "wasm"))]
use kitchen_views::{VideoView, video_view::display_settings};

use crate::data::store::{AppEvent, Floating, Store, file_label};
use crate::screens::explore::ExploreVm;
use crate::ui::widgets::{PanelHeader, Section};

use super::panels::{DockToggle, SettingsPanel, side_panel, source_facts};

pub struct InspectorPanel {
    store: Entity<Store>,
    dock: DockToggle,
    focus: FocusHandle,
    settings: Entity<SettingsPanel>,
    /// The video inspected (its panel clicked), until a view or a source is picked.
    #[cfg(not(target_family = "wasm"))]
    video: Option<(PathBuf, Entity<VideoView>)>,
    _subs: Vec<Subscription>,
}

side_panel!(InspectorPanel, "dspk-app.inspector", "Inspector");

impl InspectorPanel {
    pub fn new(explore: Entity<ExploreVm>, dock: DockToggle, cx: &mut Context<Self>) -> Self {
        let store = explore.read(cx).store().clone();
        let settings = cx.new(|cx| SettingsPanel::new(explore.clone(), dock.clone(), cx));
        let subs = vec![
            cx.observe(&settings, |_, _, cx| cx.notify()),
            cx.subscribe(&store, |_this, _, e: &AppEvent, cx| {
                #[cfg(not(target_family = "wasm"))]
                if matches!(e, AppEvent::Picked | AppEvent::RecordingChanged) {
                    _this.video = None;
                }
                if matches!(e, AppEvent::Picked | AppEvent::Status | AppEvent::RecordingChanged | AppEvent::Document(_))
                {
                    cx.notify();
                }
            }),
        ];
        Self {
            store,
            dock,
            focus: cx.focus_handle(),
            settings,
            #[cfg(not(target_family = "wasm"))]
            video: None,
            _subs: subs,
        }
    }

    /// Shows how `video`'s picture is shown (its panel was clicked); `None`: the focused view.
    #[cfg(not(target_family = "wasm"))]
    pub fn inspect_video(&mut self, video: Option<(PathBuf, Entity<VideoView>)>, cx: &mut Context<Self>) {
        if let Some((_, v)) = &video {
            self._subs.push(cx.observe(v, |_, _, cx| cx.notify()));
        }
        self.video = video;
        cx.notify();
    }

    /// A video: its file, and how its picture is shown.
    #[cfg(not(target_family = "wasm"))]
    fn video_sections(&self, path: &PathBuf, view: &Entity<VideoView>, cx: &mut Context<Self>) -> Vec<AnyElement> {
        let muted = cx.theme().muted_foreground;
        let me = cx.entity().downgrade();
        let mut out = vec![
            Section::new("Video")
                .child(div().text_sm().truncate().child(file_label(path)))
                .child(div().text_xs().text_color(muted).truncate().child(view.read(cx).info().format.clone()))
                .into_any_element(),
        ];
        out.extend(display_settings(view, cx));
        out.push(
            Button::new("inspector-video-back")
                .ghost()
                .small()
                .label("Back to the focused view")
                .on_click(move |_, _, cx| {
                    let _ = me.update(cx, |i, cx| i.inspect_video(None, cx));
                })
                .into_any_element(),
        );
        out
    }

    /// The file of the video inspected.
    fn inspected_video(&self) -> Option<&PathBuf> {
        #[cfg(not(target_family = "wasm"))]
        return self.video.as_ref().map(|(path, _)| path);
        #[cfg(target_family = "wasm")]
        None
    }

    fn header_extra(&self, cx: &App) -> Option<AnyElement> {
        let s = self.store.read(cx);
        let label = match (self.inspected_video(), &s.inspected) {
            (Some(path), _) | (None, Some((path, _))) => file_label(path),
            (None, None) => s.active_view()?.name.clone(),
        };
        Some(div().text_xs().text_color(cx.theme().muted_foreground).truncate().child(label).into_any_element())
    }

    /// A recording's source: what it holds (the loaded one's facts; Metadata… for the rest).
    fn source_sections(&self, path: &PathBuf, source: &str, cx: &mut Context<Self>) -> Vec<AnyElement> {
        let muted = cx.theme().muted_foreground;
        let s = self.store.read(cx);
        let entry = s.recordings().find(|r| r.path.as_ref() == Some(path)).map(|r| r.sources.entry(source).clone());
        let (store, store2, p, src) = (self.store.clone(), self.store.clone(), path.clone(), source.to_string());
        vec![
            div().text_sm().font_weight(FontWeight::SEMIBOLD).truncate().child(file_label(path)).into_any_element(),
            Section::new("Source")
                .child(div().text_xs().text_color(muted).truncate().child(dspk_session::paths::short_path(&path)))
                .children(entry.as_ref().map(|e| div().text_sm().child(e.name.clone())))
                .children(entry.as_ref().map(|e| source_facts(e, muted)))
                .when_none(&entry, |d| {
                    d.child(div().text_xs().text_color(muted).child("Not loaded: open it to see its sources."))
                })
                .into_any_element(),
            v_flex()
                .gap_1()
                .child(Button::new("inspector-metadata").outline().small().label("Metadata and placement…").on_click(
                    move |_, _, cx| {
                        store.update(cx, |s, cx| {
                            s.open_floating(Floating::Metadata { path: p.clone(), source: src.clone() }, cx)
                        })
                    },
                ))
                .child(
                    Button::new("inspector-back")
                        .ghost()
                        .small()
                        .label("Back to the focused view")
                        .on_click(move |_, _, cx| store2.update(cx, |s, cx| s.inspect(None, cx))),
                )
                .into_any_element(),
        ]
    }

    fn body(&mut self, window: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        #[cfg(not(target_family = "wasm"))]
        let video = self.video.clone().map(|(path, view)| self.video_sections(&path, &view, cx));
        #[cfg(target_family = "wasm")]
        let video = None;
        let sections = match (video, self.store.read(cx).inspected.clone()) {
            (Some(sections), _) => sections,
            (None, Some((path, source))) => self.source_sections(&path, &source, cx),
            (None, None) => self.settings.update(cx, |p, cx| p.sections(window, cx)),
        };
        v_flex()
            .id("inspector-panel")
            .test_support()
            .size_full()
            .gap_4()
            .p_3()
            .overflow_y_scroll()
            .children(sections)
            .into_any_element()
    }
}
