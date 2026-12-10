//! The Sorter section's chips (what it reads, its program, its licence) and its one line with the
//! citation as a link.

use super::*;
use gpui_kit::Hsla;

/// A short fact with its explanation on hover (instead of a grey paragraph).
pub(super) fn chip(id: &'static str, text: impl Into<SharedString>, hover: String, cx: &App) -> impl IntoElement {
    let t = cx.theme();
    div()
        .id(id)
        .px_1p5()
        .rounded_full()
        .border_1()
        .border_color(t.border)
        .text_xs()
        .text_color(t.muted_foreground)
        .child(text.into())
        .tooltip(move |w, cx| gpui_kit::component::tooltip::Tooltip::new(hover.clone()).build(w, cx))
}

/// A chip in `tone` (border and text), or the plain one.
pub(super) fn tone_chip(
    id: &'static str,
    text: impl Into<SharedString>,
    hover: String,
    tone: Option<Hsla>,
    cx: &App,
) -> impl IntoElement {
    let t = cx.theme();
    let c = tone.unwrap_or(t.muted_foreground);
    div()
        .id(id)
        .px_1p5()
        .rounded_full()
        .border_1()
        .border_color(tone.map_or(t.border, |c| c.opacity(0.5)))
        .when_some(tone, |d, c| d.bg(c.opacity(0.08)))
        .text_xs()
        .text_color(c)
        .child(text.into())
        .tooltip(move |w, cx| gpui_kit::component::tooltip::Tooltip::new(hover.clone()).build(w, cx))
}

/// A chip with an icon before its text.
pub(super) fn icon_chip(
    id: &'static str,
    icon: gpui_kit::assets::IconName,
    text: impl Into<SharedString>,
    hover: String,
    cx: &App,
) -> impl IntoElement {
    let t = cx.theme();
    h_flex()
        .id(id)
        .gap_1()
        .px_1p5()
        .rounded_full()
        .border_1()
        .border_color(t.border)
        .text_xs()
        .text_color(t.muted_foreground)
        .child(gpui_kit::component::Icon::new(icon).xsmall())
        .child(text.into())
        .tooltip(move |w, cx| gpui_kit::component::tooltip::Tooltip::new(hover.clone()).build(w, cx))
}

/// The sorter's one line, `what it is · Authors year`, the citation a link when the program gives
/// one (`Kilosort4 (Pachitariu et al. 2024): high-density …` → `high-density … · Pachitariu et al. 2024`).
pub(super) fn about_line(about: String, citation: String, cx: &App) -> AnyElement {
    let t = cx.theme();
    let (what, cite) = split_about(&about);
    let mut line = h_flex().gap_1().flex_wrap().text_xs().text_color(t.muted_foreground).child(what);
    if let Some(cite) = cite {
        line = line.child("·");
        line = if citation.is_empty() {
            line.child(cite)
        } else {
            line.child(
                div()
                    .id("sorter-citation")
                    .text_color(t.link)
                    .cursor_pointer()
                    .hover(|s| s.underline())
                    .child(cite)
                    .tooltip({
                        let c = citation.clone();
                        move |w, cx| gpui_kit::component::tooltip::Tooltip::new(c.clone()).build(w, cx)
                    })
                    .on_click(move |_, _, cx| cx.open_url(&citation)),
            )
        };
    }
    line.into_any_element()
}

/// `Name (Authors year): what` → (`what`, `Authors year`); other texts are kept whole.
fn split_about(about: &str) -> (String, Option<String>) {
    let (Some(open), Some(close)) = (about.find('('), about.find("):")) else { return (about.to_string(), None) };
    if close < open {
        return (about.to_string(), None);
    }
    let what = about[close + 2..].trim();
    if what.is_empty() {
        return (about.to_string(), None);
    }
    (what.to_string(), Some(about[open + 1..close].trim().to_string()))
}

#[cfg(test)]
mod about_tests {
    #[test]
    fn about_lines_split_into_what_and_who() {
        assert_eq!(
            super::split_about("Kilosort4 (Pachitariu et al. 2024): high-density extracellular probes"),
            ("high-density extracellular probes".to_string(), Some("Pachitariu et al. 2024".to_string()))
        );
        assert_eq!(
            super::split_about("SpyKING CIRCUS 2 (SpikeInterface)"),
            ("SpyKING CIRCUS 2 (SpikeInterface)".to_string(), None)
        );
    }
}
