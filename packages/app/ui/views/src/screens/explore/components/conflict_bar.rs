//! The bar above Explore's views after a refused save of the session: something else wrote its file
//! since it was read. Nothing is overwritten, the user picks what goes on (as Curation's bar does
//! for a curation).

use gpui_kit::component::button::{Button, ButtonVariants as _};
use gpui_kit::component::{ActiveTheme as _, Sizable as _, h_flex};
use gpui_kit::{App, Entity, InteractiveElement as _, IntoElement, ParentElement as _, SharedString, Styled as _, div};

use crate::data::store::Store;

/// The bar, when the last save was refused.
pub fn conflict_bar(store: &Entity<Store>, cx: &App) -> Option<impl IntoElement + use<>> {
    let said = format!("Not saved: {}", store.read(cx).session_conflict()?);
    let on = |f: fn(&mut Store, &mut gpui_kit::Context<Store>)| {
        let store = store.clone();
        move |_: &gpui_kit::ClickEvent, _: &mut gpui_kit::Window, cx: &mut App| store.update(cx, f)
    };
    Some(
        h_flex()
            .id("session-conflict")
            .flex_none()
            .gap_2()
            .px_3()
            .py_1()
            .border_b_1()
            .border_color(cx.theme().warning)
            .bg(cx.theme().background)
            .child(div().flex_1().min_w_0().text_sm().child(SharedString::from(said)))
            .child(
                Button::new("session-conflict-discard")
                    .ghost()
                    .small()
                    .label("Discard and read the file again")
                    .tooltip("Throws away the edits not saved, and goes on from what the file holds now")
                    .on_click(on(Store::discard_session)),
            )
            .child(
                Button::new("session-conflict-keep")
                    .ghost()
                    .small()
                    .label("Keep editing")
                    .tooltip("Goes on with these edits: they are still not saved")
                    .on_click(on(Store::keep_session)),
            ),
    )
}
