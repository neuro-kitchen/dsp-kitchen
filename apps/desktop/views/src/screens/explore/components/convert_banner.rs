//! The convert offer above Explore's views (plan 68, row 3): a recording dspk can convert opens
//! as it is, and this asks whether to make an NWB Zarr copy beside it. Nothing is converted
//! without a click, and the original is never written.

use gpui_kit::component::button::{Button, ButtonVariants as _};
use gpui_kit::component::{ActiveTheme as _, Sizable as _, h_flex};
use gpui_kit::{App, Entity, InteractiveElement as _, IntoElement, ParentElement as _, Styled as _, div, px};

use crate::data::store::{ConvertOffer, Store};

fn name(path: &std::path::Path) -> String {
    path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
}

/// The banner for the open recording's offer, if it has one.
pub fn convert_banner(store: &Entity<Store>, cx: &App) -> Option<impl IntoElement + use<>> {
    let offer = store.read(cx).convert_offer.clone()?;
    let t = cx.theme();
    let (muted, border, bg) = (t.muted_foreground, t.border, t.secondary);
    let (text, hint, accept) = match &offer {
        ConvertOffer::Convert { recording, to } => (
            format!("Convert {} to NWB Zarr?", name(recording)),
            format!("{} is written beside it: faster to read, standard, and the original stays as it is", name(to)),
            "Convert",
        ),
        ConvertOffer::OpenConverted { recording, converted } => (
            format!("{} has an NWB Zarr copy", name(recording)),
            format!("{} was converted from it in this project", name(converted)),
            "Open the copy",
        ),
    };
    let on = |f: fn(&mut Store, &mut gpui_kit::Context<Store>)| {
        let store = store.clone();
        move |_: &gpui_kit::ClickEvent, _: &mut gpui_kit::Window, cx: &mut App| store.update(cx, f)
    };
    Some(
        h_flex()
            .id("explore-convert-offer")
            .flex_none()
            .px_2()
            .py_1()
            .gap_2()
            .border_b_1()
            .border_color(border)
            .bg(bg)
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .child(div().text_sm().truncate().child(text))
                    .child(div().text_xs().text_color(muted).truncate().child(hint)),
            )
            .child(Button::new("convert-accept").primary().small().label(accept).on_click(on(Store::accept_convert)))
            .child(Button::new("convert-later").ghost().small().label("Not now").on_click(on(Store::dismiss_convert)))
            .child(
                Button::new("convert-keep")
                    .ghost()
                    .small()
                    .label("Keep as it is")
                    .tooltip("Don't offer this again for this recording in this project")
                    .on_click(on(Store::keep_original)),
            )
            .min_h(px(36.)),
    )
}
