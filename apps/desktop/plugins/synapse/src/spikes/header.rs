//! The workspace's top line: Sort | Curate, the run shown (both modes show the same one, with
//! its curation state), and opening a sorting from a file. Curate waits for a run.

use dspk_app_api::data::store::Store;
use dspk_app_api::ui::widgets::MenuSelect;
use gpui_kit::component::button::{Button, ButtonVariants as _};
use gpui_kit::component::{ActiveTheme as _, Disableable as _, Icon, Selectable as _, Sizable as _, h_flex};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::{App, Entity, IntoElement, ParentElement as _, SharedString, Styled as _, div, px};

use super::mode::{self, Mode};
use super::runs::{self, Curated};

/// The header for `current` mode.
pub fn header(store: &Entity<Store>, current: Mode, cx: &mut App) -> impl IntoElement + use<> {
    let t = cx.theme();
    let (muted, border, bg) = (t.muted_foreground, t.border, t.background);
    let runs = runs::runs(store, cx);
    let shown = runs::shown(cx);
    let can_curate = shown.is_some() || !runs.is_empty();
    let toggle = |m: Mode| {
        let store = store.clone();
        Button::new(SharedString::from(format!("spikes-mode-{}", m.title())))
            .small()
            .ghost()
            .label(m.title())
            .selected(current == m)
            .when_disabled(m == Mode::Curate && !can_curate)
            .on_click(move |_, _, cx| mode::open(&store, m, cx))
    };
    let names: Vec<SharedString> = runs
        .iter()
        .map(|r| match r.curated {
            Curated::No => r.name.clone().into(),
            c => format!("{} · {}", r.name, c.badge().unwrap_or_default()).into(),
        })
        .collect();
    let current_run = shown.as_ref().and_then(|p| runs.iter().position(|r| &r.path == p));
    let paths: Vec<_> = runs.iter().map(|r| r.path.clone()).collect();
    let pick_store = store.clone();
    let picker = MenuSelect::new("spikes-run", names, current_run, move |i, _, cx| {
        runs::show(&pick_store, paths[i].clone(), cx);
    });
    let open_store = store.clone();
    h_flex()
        .h(px(40.))
        .flex_none()
        .px_2()
        .gap_2()
        .items_center()
        .rounded(px(dspk_app_api::ui::theme::RADIUS_LG))
        .bg(bg)
        .border_b_1()
        .border_color(border)
        .child(h_flex().gap_0p5().child(toggle(Mode::Sort)).child(toggle(Mode::Curate)))
        .child(div().w(px(1.)).h(px(20.)).bg(border))
        .child(div().text_xs().text_color(muted).child(if runs.is_empty() { "No run yet" } else { "Run" }))
        .child(div().w(px(260.)).child(picker))
        .when(!can_curate, |d| {
            d.child(div().text_xs().text_color(muted).child("Run a sorting (or open one) to curate it."))
        })
        .child(div().flex_1())
        .child(
            Button::new("spikes-open-sorting")
                .small()
                .ghost()
                .icon(Icon::new(gpui_kit::assets::IconName::FolderOpen))
                .label("Open sorting…")
                .tooltip("A .sorting.zarr or a Phy folder: curated with or without its recording")
                .on_click(move |_, w, cx| crate::explore_section::open_sorting_for_curation(&open_store, w, cx)),
        )
}

trait WhenDisabled {
    fn when_disabled(self, off: bool) -> Self;
}

impl WhenDisabled for Button {
    /// Disabled, with why in the tooltip.
    fn when_disabled(self, off: bool) -> Self {
        if off { self.disabled(true).tooltip("Run a sorting first, or open one") } else { self }
    }
}
