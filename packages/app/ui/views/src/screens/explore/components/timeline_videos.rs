//! The Videos section of Explore's Timeline tab: the open recording's videos, each a bar over
//! the recording's time (they match it for now: the whole length; plan 74 places them).
//! Right-click: take it off the recording (the file stays).

use std::path::PathBuf;

use gpui_kit::assets::IconName;
use gpui_kit::component::menu::{ContextMenuExt as _, PopupMenu, PopupMenuItem};
use gpui_kit::component::{ActiveTheme as _, Icon, Sizable as _, h_flex, v_flex};
use gpui_kit::{
    AnyElement, App, Entity, InteractiveElement as _, IntoElement, ParentElement as _, Styled as _, div, px,
};

use crate::data::store::{Store, file_label};

/// One row per video of `videos`.
pub(super) fn rows(store: &Entity<Store>, videos: &[PathBuf], cx: &App) -> Vec<AnyElement> {
    let t = cx.theme();
    let (muted, border, bar) = (t.muted_foreground, t.border, t.primary);
    videos
        .iter()
        .enumerate()
        .map(|(i, path)| {
            #[cfg(not(target_family = "wasm"))]
            let (store, gone) = (store.clone(), path.clone());
            #[cfg(target_family = "wasm")]
            let _ = store;
            let row = v_flex()
                .id(("timeline-video", i))
                .p_1p5()
                .gap_1()
                .rounded_md()
                .child(
                    h_flex()
                        .gap_1p5()
                        .child(Icon::new(IconName::Camera).xsmall().text_color(muted))
                        .child(div().flex_1().min_w_0().truncate().text_sm().child(file_label(path))),
                )
                .child(
                    div()
                        .h(px(8.))
                        .w_full()
                        .rounded_sm()
                        .bg(border)
                        .child(div().size_full().rounded_sm().bg(bar.opacity(0.5))),
                )
                .child(div().text_xs().text_color(muted).child("matches the recording (started together)"));
            #[cfg(not(target_family = "wasm"))]
            let row = row.context_menu(move |m: PopupMenu, _, _| {
                let (store, gone) = (store.clone(), gone.clone());
                m.item(PopupMenuItem::new("Take off the recording").on_click(move |_, _, cx| {
                    store.update(cx, |s, cx| s.remove_video(&gone, cx));
                }))
            });
            row.into_any_element()
        })
        .collect()
}
