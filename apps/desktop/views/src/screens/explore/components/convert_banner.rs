//! The convert offer above Explore's views (plan 68, row 3): a recording dspk can convert opens
//! as it is, and this asks whether to make an NWB Zarr copy beside it. Nothing is converted
//! without a click, and the original is never written.

use gpui_kit::component::button::{Button, ButtonVariants as _};
use gpui_kit::component::{ActiveTheme as _, Sizable as _, h_flex, v_flex};
use gpui_kit::{
    App, Entity, InteractiveElement as _, IntoElement, ParentElement as _, PathPromptOptions, Styled as _, div, px,
};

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
            format!("Make an NWB Zarr copy of {}?", name(recording)),
            format!("{}: opens faster and in other NWB tools. Your file is not changed.", name(to)),
            "Convert…",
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

/// Where the copy goes: beside the recording, or a folder the user picks. Over the views, as
/// Add view's dialog; nothing is written until one is chosen.
pub fn convert_dialog(store: &Entity<Store>, cx: &App) -> Option<impl IntoElement + use<>> {
    let s = store.read(cx);
    let Some(ConvertOffer::Convert { recording, to }) = s.convert_offer.clone().filter(|_| s.convert_asking) else {
        return None;
    };
    let t = cx.theme();
    let (muted, border, popover) = (t.muted_foreground, t.border, t.popover);
    let folder = recording.parent().map(std::path::Path::to_path_buf).unwrap_or_default();
    let cancel = {
        let store = store.clone();
        move |cx: &mut App| store.update(cx, |s, cx| s.cancel_convert(cx))
    };
    let beside = {
        let (store, folder) = (store.clone(), folder.clone());
        move |_: &gpui_kit::ClickEvent, _: &mut gpui_kit::Window, cx: &mut App| {
            let folder = folder.clone();
            store.update(cx, |s, cx| s.convert_to(folder, cx))
        }
    };
    let pick = {
        let store = store.clone();
        move |_: &gpui_kit::ClickEvent, _: &mut gpui_kit::Window, cx: &mut App| {
            let rx = cx.prompt_for_paths(PathPromptOptions {
                files: false,
                directories: true,
                multiple: false,
                prompt: Some("Save the NWB Zarr copy here".into()),
            });
            let store = store.clone();
            cx.spawn(async move |cx| {
                let Ok(Ok(Some(paths))) = rx.await else { return };
                let Some(folder) = paths.into_iter().next() else { return };
                let _ = store.update(cx, |s, cx| s.convert_to(folder, cx));
            })
            .detach();
        }
    };
    let card = v_flex()
        .id("convert-dialog")
        .occlude()
        .w(px(460.))
        .p_4()
        .gap_3()
        .rounded_lg()
        .border_1()
        .border_color(border)
        .bg(popover)
        .shadow_lg()
        .on_mouse_down(gpui_kit::MouseButton::Left, |_, _, cx| cx.stop_propagation())
        .child(div().text_sm().font_weight(gpui_kit::FontWeight::SEMIBOLD).child("Where should the copy go?"))
        .child(div().text_xs().text_color(muted).child(format!(
            "dsp-kitchen writes {} in NWB Zarr. {} itself is not changed.",
            name(&to),
            name(&recording)
        )))
        .child(
            v_flex()
                .gap_1()
                .child(Button::new("convert-beside").primary().label("Save beside the recording").on_click(beside))
                .child(div().text_xs().text_color(muted).truncate().child(folder.display().to_string())),
        )
        .child(Button::new("convert-pick").outline().label("Choose another folder…").on_click(pick))
        .child(h_flex().justify_end().child(Button::new("convert-cancel").ghost().small().label("Cancel").on_click({
            let cancel = cancel.clone();
            move |_, _, cx| cancel(cx)
        })));
    Some(
        div()
            .id("convert-backdrop")
            .absolute()
            .inset_0()
            .bg(gpui_kit::black().opacity(0.35))
            .flex()
            .items_start()
            .justify_center()
            .pt(px(64.))
            .on_mouse_down(gpui_kit::MouseButton::Left, move |_, _, cx| cancel(cx))
            .child(card),
    )
}
