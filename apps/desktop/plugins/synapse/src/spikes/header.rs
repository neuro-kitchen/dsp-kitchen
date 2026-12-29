//! The workspace's controls in the app's menu row, after Edit, View, Process, Export: the run
//! shown (both modes show the same one, with its curation state), opening a sorting from a file,
//! and Sort | Curate in the right corner (icons when the window is narrow). Curate waits for a
//! run.

use dspk_app_api::data::store::{AppEvent, Store};
use dspk_app_api::ui::widgets::MenuSelect;
use gpui_kit::assets::IconName;
use gpui_kit::component::button::{Button, ButtonVariants as _};
use gpui_kit::component::{ActiveTheme as _, Disableable as _, Icon, Selectable as _, Sizable as _, h_flex};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::{
    Context, Entity, IntoElement, ParentElement as _, Render, SharedString, Styled as _, Subscription, Window, div, px,
};
use kitchen_shell::TitleFit;

use super::mode::{self, Mode};
use super::run_name::RunNameShown as _;
use super::runs::{self, Curated};
use crate::{SynapseEvent, state};

/// The menu row's part of the Spike sorting workspace.
pub struct SpikesBar {
    store: Entity<Store>,
    _subs: Vec<Subscription>,
}

impl SpikesBar {
    pub fn new(store: Entity<Store>, cx: &mut Context<Self>) -> Self {
        let mut subs = vec![cx.subscribe(&store, |_, _, e: &AppEvent, cx| {
            if matches!(e, AppEvent::Document(_) | AppEvent::RecordingChanged | AppEvent::JobChanged) {
                cx.notify();
            }
        })];
        if let Some(st) = state(cx) {
            subs.push(cx.subscribe(&st, |_, _, e: &SynapseEvent, cx| {
                if matches!(
                    e,
                    SynapseEvent::ModeChanged
                        | SynapseEvent::RunsChanged
                        | SynapseEvent::SortingLoaded(_)
                        | SynapseEvent::Curated(_)
                ) {
                    cx.notify();
                }
            }));
        }
        Self { store, _subs: subs }
    }
}

impl Mode {
    fn icon(self) -> IconName {
        match self {
            Mode::Sort => IconName::SlidersHorizontal,
            Mode::Curate => IconName::Microscope,
        }
    }
}

impl Render for SpikesBar {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let store = &self.store;
        let current = mode::shown(store, cx);
        let icons = kitchen_shell::fit(window) <= TitleFit::Compact;
        let muted = cx.theme().muted_foreground;
        let runs = runs::runs(store, cx);
        let shown = runs::shown(cx);
        let can_curate = shown.is_some() || !runs.is_empty();
        let toggle = |m: Mode| {
            let store = store.clone();
            let b = Button::new(SharedString::from(format!("spikes-mode-{}", m.title())))
                .xsmall()
                .ghost()
                .selected(current == m)
                .on_click(move |_, _, cx| mode::open(&store, m, cx));
            let b = if icons { b.icon(Icon::new(m.icon())).tooltip(m.title()) } else { b.label(m.title()) };
            if m == Mode::Curate && !can_curate {
                b.disabled(true).tooltip("Run a sorting first, or open one")
            } else {
                b
            }
        };
        let names: Vec<SharedString> = runs
            .iter()
            .map(|r| match r.curated {
                Curated::No => r.label.long().into(),
                c => format!("{} · {}", r.label.long(), c.badge().unwrap_or_default()).into(),
            })
            .collect();
        let current_run = shown.as_ref().and_then(|p| runs.iter().position(|r| &r.path == p));
        let paths: Vec<_> = runs.iter().map(|r| r.path.clone()).collect();
        let pick_store = store.clone();
        let picker = MenuSelect::new("spikes-run", names, current_run, move |i, _, cx| {
            runs::show(&pick_store, paths[i].clone(), cx);
        });
        let open_store = store.clone();
        let open = Button::new("spikes-open-sorting")
            .xsmall()
            .ghost()
            .icon(Icon::new(IconName::FolderOpen))
            .tooltip("Open a sorting: a .sorting.zarr or a Phy folder, curated with or without its recording")
            .on_click(move |_, w, cx| crate::explore_section::open_sorting_for_curation(&open_store, w, cx));
        h_flex()
            .size_full()
            .gap_2()
            .items_center()
            .child(div().text_xs().text_color(muted).flex_none().child(if runs.is_empty() {
                "No run yet"
            } else {
                "Run"
            }))
            .child(div().w(px(if icons { 160. } else { 240. })).flex_none().child(picker))
            .child(open.when(!icons, |b| b.label("Open sorting…")))
            .child(div().flex_1())
            .child(h_flex().flex_none().gap_0p5().child(toggle(Mode::Sort)).child(toggle(Mode::Curate)))
    }
}
