//! Explore's Timeline panel: the sorting linked to the active view (opened in Curate, detached),
//! and opening one ([`open`]).

use std::path::PathBuf;

use dspk_app_api::data::store::Store;
use dspk_session::command::SessionCommand;
use dspk_session::session::ViewDoc;
use gpui_kit::component::button::{Button, ButtonVariants as _};
use gpui_kit::component::{ActiveTheme as _, Sizable as _, h_flex};
use gpui_kit::{AnyElement, App, Entity, InteractiveElement as _, IntoElement, ParentElement as _, Styled as _, div};

use crate::{ID, sorting_of};

mod open;

pub use open::{open_server_sorting, open_sorting_for_curation, pick_and_attach};

fn detach(store: &Entity<Store>, view: &ViewDoc) -> impl IntoElement {
    let (store, view) = (store.clone(), view.clone());
    Button::new("detach-sorting").ghost().xsmall().label("Detach").on_click(move |_, _, cx| {
        let data = crate::plugin_data(&view, None, None);
        let _ = store.update(cx, |s, cx| {
            s.execute(SessionCommand::SetPluginData { view: view.id.clone(), plugin: ID.into(), data }, cx)
        });
    })
}

/// The Timeline panel's Sortings section: the active view's sorting (open it in Curation, or
/// detach it), or how to add one.
pub fn timeline_section(store: &Entity<Store>, cx: &mut App) -> AnyElement {
    let muted = cx.theme().muted_foreground;
    let Some(view) = store.read(cx).active_view().cloned() else {
        return div().px_1().text_xs().text_color(muted).child("Open a recording first").into_any_element();
    };
    let Some(path) = sorting_of(&view) else {
        return div().px_1().text_xs().text_color(muted).child("None yet: + → Sorting…").into_any_element();
    };
    let name = path.file_name().map_or_else(|| path.display().to_string(), |n| n.to_string_lossy().into_owned());
    let store2 = store.clone();
    h_flex()
        .id("timeline-sorting")
        .gap_1()
        .px_1()
        .items_center()
        .child(gpui_kit::component::Icon::new(gpui_kit::assets::IconName::Microscope).xsmall().text_color(muted))
        .child(div().flex_1().min_w_0().truncate().text_sm().child(name))
        .child(Button::new("timeline-curate").ghost().xsmall().label("Curate").tooltip("Curate it").on_click(
            move |_, _, cx| {
                crate::spikes::mode::open_curate(&store2, cx);
            },
        ))
        .child(detach(store, &view))
        .into_any_element()
}

/// Links `path` to view `view` (its runs kept).
pub fn link(s: &mut Store, view: &str, path: PathBuf, cx: &mut gpui_kit::Context<Store>) {
    let Some(v) = s.doc.view(view).cloned() else { return };
    let data = crate::plugin_data(&v, Some(&path), None);
    let _ = s.execute(SessionCommand::SetPluginData { view: view.to_string(), plugin: ID.into(), data }, cx);
}
