//! The plugin's page in the Programs window: the sorter programs this version runs (from the
//! registry, [`dspk_sorter_cli::PROGRAMS`] on a computer; the server's answer on a page it serves),
//! each with the sorters it provides, its size and path; installing, asking again, removing.

use std::path::PathBuf;

use dspk_electrophysiology::sorting::describe::SorterInfo;
use gpui_kit::assets::IconName;
use gpui_kit::component::button::{Button, ButtonVariants as _};
use gpui_kit::component::{ActiveTheme as _, Disableable as _, Icon, Sizable as _, h_flex, v_flex};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::{AnyElement, App, IntoElement, ParentElement as _, SharedString, Styled as _, Window, div, px};
use kitchen_shell::ProgramsPage;
use kitchen_ui::theme::fonts;

use crate::state;

/// The Sorters page.
pub fn page() -> ProgramsPage {
    ProgramsPage::new("Sorters", IconName::AudioWaveform, body).folder(|_| install_dir())
}

/// Where this version's sorter programs are installed (none in a browser).
fn install_dir() -> Option<PathBuf> {
    #[cfg(not(target_family = "wasm"))]
    {
        let p = dspk_sorter_cli::PROGRAMS.first()?;
        Some(dspk_hub::programs::install_dir(&p.release, env!("CARGO_PKG_VERSION")))
    }
    #[cfg(target_family = "wasm")]
    None
}

fn chip(text: impl Into<SharedString>, cx: &App) -> impl IntoElement {
    let t = cx.theme();
    div().px(px(7.)).rounded_full().bg(t.secondary).text_xs().text_color(t.muted_foreground).child(text.into())
}

/// A program's sorters as chips: their name and licence (from what the program said).
fn provides(names: &[&str], described: &[SorterInfo], cx: &App) -> impl IntoElement {
    h_flex().flex_wrap().gap(px(4.)).children(names.iter().map(|n| match described.iter().find(|s| s.name == *n) {
        Some(s) => chip(format!("{} · {} parameters · {}", s.title, s.params.len(), s.license), cx),
        None => chip(n.to_string(), cx),
    }))
}

fn body(_: &mut Window, cx: &mut App) -> AnyElement {
    let Some(st) = state(cx) else { return div().into_any_element() };
    let (described, error, installing) = {
        let s = st.read(cx);
        let d = s.sorters.as_ref().and_then(|d| d.as_ref().ok()).map(|d| d.sorters.clone()).unwrap_or_default();
        let e = s.sorters.as_ref().and_then(|d| d.as_ref().err()).cloned();
        (d, e, s.installing)
    };
    let t = cx.theme();
    let (muted, border, danger) = (t.muted_foreground, t.border, t.danger);
    let (st_install, st_again) = (st.clone(), st.clone());
    let actions = h_flex()
        .gap(px(6.))
        .child(div().flex_1().text_xs().text_color(muted).child(
            "Sorters run as separate programs, each with its own licence, so they never weigh on the app. \
             This version's are checked against the release manifest (SHA-256 and size).",
        ))
        .when(dspk_app_api::platform::LOCAL_FILES, |d| {
            d.child(
                Button::new("programs-sorters-install")
                    .primary()
                    .small()
                    .icon(Icon::new(IconName::ArrowDown))
                    .label(if installing { "Installing…" } else { "Install" })
                    .tooltip("Download this version's sorter programs for this computer")
                    .disabled(installing)
                    .on_click(move |_, _, cx| st_install.update(cx, |s, cx| s.install_sorters(cx))),
            )
        })
        .child(
            Button::new("programs-sorters-again")
                .ghost()
                .small()
                .label("Look again")
                .on_click(move |_, _, cx| st_again.update(cx, |s, cx| s.describe_sorters(cx))),
        );
    let mut col = v_flex().gap(px(10.)).child(actions);
    if let Some(e) = error {
        col = col.child(div().text_xs().text_color(danger).child(e));
    }
    // A page served by a server: the server's sorters, read-only
    if dspk_app_api::platform::remote::served() || !dspk_app_api::platform::LOCAL_FILES {
        let names: Vec<&str> = described.iter().map(|s| s.name.as_str()).collect();
        return col
            .child(div().text_sm().child("The server's sorters (its admin installs them):"))
            .child(provides(&names, &described, cx))
            .into_any_element();
    }
    #[cfg(not(target_family = "wasm"))]
    for p in &dspk_sorter_cli::PROGRAMS {
        let path = p.sorters.first().and_then(|s| dspk_electrophysiology::sorting::programs::locate(s));
        let ours = path.as_ref().zip(install_dir()).is_some_and(|(p, d)| p.starts_with(d));
        let size =
            path.as_ref().and_then(|p| std::fs::metadata(p).ok()).map(|m| format!("{:.0} MB", m.len() as f64 / 1e6));
        let state_chip = match (&path, ours) {
            (None, _) => "not installed",
            (Some(_), true) => "✓ installed",
            (Some(_), false) => "✓ found beside the app (a build)",
        };
        let check = st.read(cx).checks.get(p.release.name).cloned();
        let check_chip = match &check {
            None => None,
            Some(None) => Some("checking…".to_string()),
            Some(Some(Ok(true))) => Some("✓ matches its release".to_string()),
            Some(Some(Ok(false))) => Some("✗ changed since it was installed: install again".to_string()),
            Some(Some(Err(e))) => Some(e.clone()),
        };
        let (reveal, st_rm, st_check) = (path.clone(), st.clone(), st.clone());
        col = col.child(
            v_flex()
                .gap(px(8.))
                .p(px(12.))
                .rounded(px(8.))
                .border_1()
                .border_color(border)
                .child(
                    h_flex()
                        .gap(px(8.))
                        .items_center()
                        .child(Icon::new(IconName::Package).small())
                        .child(div().flex_1().font_family(fonts::MONO).text_sm().child(p.release.name))
                        .child(chip(state_chip, cx)),
                )
                .child(provides(p.sorters, &described, cx))
                .when_some(check_chip, |d, c| d.child(div().text_xs().text_color(muted).child(c)))
                .when_some(path.as_ref(), |d, path| {
                    d.child(
                        h_flex()
                            .gap(px(16.))
                            .text_xs()
                            .child(div().text_color(muted).child("Size"))
                            .child(div().font_family(fonts::MONO).child(size.clone().unwrap_or_default()))
                            .child(div().text_color(muted).child("Path"))
                            .child(
                                div()
                                    .flex_1()
                                    .min_w_0()
                                    .truncate()
                                    .font_family(fonts::MONO)
                                    .child(path.display().to_string()),
                            ),
                    )
                })
                .when(path.is_some(), |d| {
                    d.child(
                        h_flex()
                            .gap(px(6.))
                            .child(
                                Button::new(SharedString::from(format!("programs-reveal-{}", p.release.name)))
                                    .ghost()
                                    .xsmall()
                                    .label("Show in folder")
                                    .on_click(move |_, _, cx| {
                                        if let Some(dir) = reveal.as_ref().and_then(|p| p.parent()) {
                                            cx.open_url(&format!("file://{}", dir.display()));
                                        }
                                    }),
                            )
                            .child(div().flex_1())
                            // Only what the app installed is checked or removed here (a build's own stay)
                            .when(ours, |d| {
                                d.child(
                                    Button::new(SharedString::from(format!("programs-verify-{}", p.release.name)))
                                        .ghost()
                                        .xsmall()
                                        .label("Check")
                                        .tooltip("Read the file and compare it with its release (SHA-256 and size)")
                                        .on_click(move |_, _, cx| st_check.update(cx, |s, cx| s.verify_program(p, cx))),
                                )
                                .child(
                                    Button::new(SharedString::from(format!("programs-remove-{}", p.release.name)))
                                        .ghost()
                                        .xsmall()
                                        .label("Remove")
                                        .on_click(move |_, _, cx| st_rm.update(cx, |s, cx| s.remove_program(p, cx))),
                                )
                            }),
                    )
                }),
        );
    }
    col.into_any_element()
}
