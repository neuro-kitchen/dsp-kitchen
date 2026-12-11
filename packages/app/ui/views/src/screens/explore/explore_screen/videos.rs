//! The open recording's videos in Explore's dock: one [`VideoPanel`] each, beside the views,
//! on one clock that follows the app's playhead.

use std::path::PathBuf;

use gpui_kit::base::Placement;
use gpui_kit::base::dock::{DockPlacement, InsertTarget, PanelId};
use gpui_kit::component::dock::panel_handle;
use gpui_kit::{AppContext as _, Context, Entity, Subscription, Window};

use super::ExploreView;
use super::RightPanel;
use crate::screens::explore::components::video_panel::{VideoClock, VideoPanel, VideoPanelEvent};

/// Explore's videos: their clock (made with the first one) and their panels by file.
#[derive(Default)]
pub struct Videos {
    clock: Option<VideoClock>,
    panels: Vec<(PathBuf, Entity<VideoPanel>)>,
    /// Each panel's clicks (its display in the Inspector).
    subs: Vec<Subscription>,
}

impl ExploreView {
    /// "Add view → Video": the recording's videos shown again when one is closed, else a video
    /// added (the file dialog).
    pub(super) fn add_or_show_videos(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let closed = self.store.read(cx).videos().iter().any(|p| {
            !self.videos.panels.iter().any(|(q, v)| {
                q == p
                    && self
                        .dock
                        .read(cx)
                        .layout(DockPlacement::Center)
                        .and_then(|l| l.find_panel_node(PanelId::from(v.entity_id())))
                        .is_some()
            })
        });
        if closed {
            self.sync_videos(window, cx);
        } else {
            #[cfg(not(target_family = "wasm"))]
            crate::commands::prompt_add_video(&self.store, cx);
        }
    }

    /// Shows the open recording's videos (each once, to the right of the views; again when its
    /// tab was closed or the views were laid out anew) and closes those it no longer has.
    pub(super) fn sync_videos(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let wanted: Vec<PathBuf> = self.store.read(cx).videos().to_vec();
        // Gone from the recording: their tabs close
        let gone: Vec<Entity<VideoPanel>> =
            self.videos.panels.iter().filter(|(p, _)| !wanted.contains(p)).map(|(_, v)| v.clone()).collect();
        self.videos.panels.retain(|(p, _)| wanted.contains(p));
        for panel in gone {
            self.dock.update(cx, |d, cx| d.remove_panel(panel, window, cx));
        }
        if wanted.is_empty() {
            return;
        }
        let clock = match &self.videos.clock {
            Some(c) => c.clock.clone(),
            None => {
                let c = VideoClock::new(&self.store, cx);
                let clock = c.clock.clone();
                self.videos.clock = Some(c);
                clock
            }
        };
        for path in wanted {
            let existing = self.videos.panels.iter().find(|(p, _)| *p == path).map(|(_, v)| v.clone());
            let panel = match existing {
                Some(v) => {
                    let id = PanelId::from(v.entity_id());
                    if self.dock.read(cx).layout(DockPlacement::Center).and_then(|l| l.find_panel_node(id)).is_some() {
                        continue;
                    }
                    v
                }
                None => {
                    let v = cx.new(|cx| VideoPanel::new(path.clone(), clock.clone(), self.store.clone(), cx));
                    let p = path.clone();
                    self.videos.subs.push(cx.subscribe(&v, move |this, panel, e: &VideoPanelEvent, cx| {
                        let VideoPanelEvent::Inspect = e;
                        if let Some(view) = panel.read(cx).view() {
                            this.inspector.update(cx, |i, cx| i.inspect_video(Some((p.clone(), view)), cx));
                            this.open_right(RightPanel::Inspector, cx);
                        }
                    }));
                    self.videos.panels.push((path.clone(), v.clone()));
                    v
                }
            };
            // To the right of the views (the first video splits the centre; later ones join it)
            let beside = self.videos.panels.iter().map(|(_, v)| PanelId::from(v.entity_id())).find(|id| {
                *id != PanelId::from(panel.entity_id())
                    && self.dock.read(cx).layout(DockPlacement::Center).and_then(|l| l.find_panel_node(*id)).is_some()
            });
            let id = PanelId::from(panel.entity_id());
            self.dock.update(cx, |d, cx| {
                let root = d.layout(DockPlacement::Center).map(|l| l.root().id());
                d.add_panel_view(panel_handle(panel.clone()), DockPlacement::Center, None, window, cx);
                let target = match beside {
                    Some(other) => d
                        .layout(DockPlacement::Center)
                        .and_then(|l| l.find_panel_node(other))
                        .map(|node| InsertTarget::Tabs { node, ix: None, activate: true }),
                    None => root.map(|node| InsertTarget::Split { node, placement: Placement::Right, size: None }),
                };
                if let Some(target) = target {
                    d.move_panel(id, target, window, cx);
                }
            });
        }
        cx.notify();
    }
}
