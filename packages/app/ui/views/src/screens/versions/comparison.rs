//! A step's newer version: a quiet mark on the step ([`mark`]), and the comparison it opens over the
//! views ([`dialog`]): both traces over each other, their difference below on its own scale, the
//! numbers, and Take or Keep. An older version is a right choice: nothing here warns.

use dspk_app_api::screens::versions::{
    Columns, ComparedChannel, Comparing, Comparison, Open, VersionsVm, joined, number, range_of, size_of,
};
use gpui_kit::component::button::{Button, ButtonVariants as _};
use gpui_kit::component::{ActiveTheme as _, Sizable as _, h_flex, v_flex};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::{
    AnyElement, App, AppContext as _, Bounds, Context, Entity, FontWeight, Global, Hsla, InteractiveElement as _,
    IntoElement, MouseButton, ParentElement as _, Render, SharedString, Styled as _, Subscription, Window, canvas, div,
    point, px, size,
};

use crate::data::store::Store;

/// The comparison of the app's window.
struct Shared(Entity<VersionsDialog>);

impl Global for Shared {}

/// Follows the session of `store`. Once, when the app is made: before it [`mark`] and [`dialog`]
/// draw nothing.
pub fn install(store: &Entity<Store>, cx: &mut App) {
    let vm = cx.new(|cx| VersionsVm::new(store.clone(), cx));
    let dialog = cx.new(|cx| VersionsDialog { _sub: cx.observe(&vm, |_, _, cx| cx.notify()), vm });
    cx.set_global(Shared(dialog));
}

/// The mark of `step`, when its operation has a newer version. Opens the comparison.
pub fn mark(step: &str, cx: &App) -> Option<impl IntoElement + use<>> {
    let vm = cx.try_global::<Shared>()?.0.read(cx).vm.clone();
    let update = vm.read(cx).update_of(step)?;
    let tip = format!(
        "Made with version {} of {}, and it keeps it. Version {} can be compared on your recording",
        update.pinned, update.op, update.newest
    );
    let step = step.to_string();
    Some(
        Button::new(SharedString::from(format!("op-version-{step}")))
            .ghost()
            .xsmall()
            .label("newer version")
            .tooltip(tip)
            .on_click(move |_, _, cx| vm.update(cx, |vm, cx| vm.compare(&step, cx))),
    )
}

/// The comparison, drawn over the views while it is open. A child of what has `relative()`.
pub fn dialog(cx: &App) -> Option<impl IntoElement + use<>> {
    Some(cx.try_global::<Shared>()?.0.clone())
}

struct VersionsDialog {
    vm: Entity<VersionsVm>,
    _sub: Subscription,
}

impl Render for VersionsDialog {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let vm = self.vm.read(cx);
        let Some(open) = vm.open() else { return div() };
        let card = card(&self.vm, open, cx);
        let vm = self.vm.clone();
        div()
            .absolute()
            .inset_0()
            .bg(gpui_kit::black().opacity(0.35))
            .flex()
            .items_start()
            .justify_center()
            .pt(px(48.))
            .on_mouse_down(MouseButton::Left, move |_, _, cx| vm.update(cx, |vm, cx| vm.close(cx)))
            .child(card)
    }
}

fn card(vm: &Entity<VersionsVm>, open: &Open, cx: &App) -> AnyElement {
    let theme = cx.theme();
    let muted = theme.muted_foreground;
    let update = &open.update;
    let on = |f: fn(&mut VersionsVm, &mut Context<VersionsVm>)| {
        let vm = vm.clone();
        move |_: &gpui_kit::ClickEvent, _: &mut Window, cx: &mut App| vm.update(cx, f)
    };
    let reach = match (&update.recipe, update.views.len()) {
        (Some(recipe), _) => Some(format!("It is a step of the recipe {recipe}: taking it changes every use of it.")),
        (None, n) if n > 1 => Some(format!("{n} views have this step: taking it changes them all.")),
        _ => None,
    };
    let body = match &open.state {
        Comparing::Working(part) => {
            let line = format!("Computing both on a part of your recording: {:.0} %", part * 100.0);
            div().py_4().text_sm().text_color(muted).child(line).into_any_element()
        }
        Comparing::Failed(why) => div().py_4().text_sm().child(why.clone()).into_any_element(),
        Comparing::Done(found) => compared(vm, found, open.channel, cx),
    };
    v_flex()
        .id("versions-dialog")
        .occlude()
        .w(px(640.))
        .max_w_full()
        .p_4()
        .gap_3()
        .rounded_lg()
        .border_1()
        .border_color(theme.border)
        .bg(theme.popover)
        .shadow_lg()
        .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
        .child(
            div()
                .text_sm()
                .font_weight(FontWeight::SEMIBOLD)
                .child(format!("{}: version {} and version {}", update.op, update.pinned, update.newest)),
        )
        .child(div().text_sm().child(update.changed.clone()))
        .child(body)
        .children(reach.map(|line| div().text_xs().text_color(muted).child(line)))
        .children(open.refused.clone().map(|why| div().text_sm().child(format!("Not taken: {why}"))))
        .child(
            h_flex()
                .justify_end()
                .gap_2()
                .child(
                    Button::new("versions-keep")
                        .outline()
                        .small()
                        .label(format!("Keep version {}", update.pinned))
                        .tooltip("The step computes what it did: nothing changes")
                        .on_click(on(VersionsVm::close)),
                )
                .child(
                    Button::new("versions-take")
                        .outline()
                        .small()
                        .label(format!("Take version {}", update.newest))
                        .tooltip("The step computes with it from now on. Undo gives the older one back")
                        .on_click(on(VersionsVm::take)),
                ),
        )
        .into_any_element()
}

/// The traces, their difference, and the numbers of `found`; the channel at `place` is drawn.
fn compared(vm: &Entity<VersionsVm>, found: &Comparison, place: usize, cx: &App) -> AnyElement {
    let theme = cx.theme();
    let (muted, pinned, other) = (theme.muted_foreground, theme.foreground.opacity(0.55), theme.primary);
    let Some(channel) = found.channels.get(place).or(found.channels.first()) else { return div().into_any_element() };
    let unit = found.unit.as_str();
    let said = &found.difference;
    let key = |color: Hsla, text: String| {
        h_flex().gap_1().child(div().w(px(12.)).h(px(3.)).rounded_full().bg(color)).child(text)
    };
    let picks = (found.channels.len() > 1).then(|| {
        h_flex().gap_1().flex_wrap().children(found.channels.iter().enumerate().map(|(i, c)| {
            let vm = vm.clone();
            Button::new(SharedString::from(format!("versions-channel-{}", c.channel)))
                .xsmall()
                .map(|b| if i == place { b.outline() } else { b.ghost() })
                .label(c.channel.to_string())
                .on_click(move |_, _, cx| vm.update(cx, |vm, cx| vm.show_channel(i, cx)))
        }))
    });
    let mut numbers = vec![
        (
            "Largest difference",
            match &said.largest_at {
                Some(at) => format!("{}, channel {} at {:.4} s", number(said.largest, unit), at.channel, at.sec),
                None => "none: both give the same numbers here".to_string(),
            },
        ),
        ("Difference, rms", number(said.rms, unit)),
        (
            "Relative to the signal",
            match said.relative {
                Some(part) => format!("{} of {} rms", number(part * 100.0, "%"), number(said.signal_rms, unit)),
                None => "the signal is zero here".to_string(),
            },
        ),
    ];
    if said.not_finite > 0 {
        numbers.push(("Not a number in one of them", format!("{} samples, left out", said.not_finite)));
    }
    let caption = |text: String| div().text_xs().text_color(muted).child(text);
    v_flex()
        .gap_2()
        .child(
            h_flex()
                .gap_3()
                .text_xs()
                .text_color(muted)
                .child(key(pinned, format!("version {}", found.pinned)))
                .child(key(other, format!("version {}", found.other)))
                .child(format!(
                    "channel {}, {:.3} to {:.3} s of the recording",
                    channel.channel, found.start_sec, found.end_sec
                )),
        )
        .children(picks)
        .child(both(channel, pinned, other, theme.border))
        .children(range_of(channel).map(|(lo, hi)| {
            caption(format!("From {} to {}", number(f64::from(lo), unit), number(f64::from(hi), unit)))
        }))
        .child(difference(&channel.difference, other, theme.border))
        .child(caption(match size_of(&channel.difference) {
            0.0 => "No difference on this channel".to_string(),
            size => format!("The difference, on its own scale: up to {}", number(f64::from(size), unit)),
        }))
        .child(v_flex().gap_1().children(numbers.into_iter().map(|(name, value)| {
            h_flex()
                .text_xs()
                .child(div().w(px(170.)).flex_none().text_color(muted).child(name))
                .child(div().flex_1().min_w_0().child(value))
        })))
        .into_any_element()
}

/// Both traces over each other, on one scale.
fn both(channel: &ComparedChannel, pinned: Hsla, other: Hsla, border: Hsla) -> AnyElement {
    let range = range_of(channel).unwrap_or((-1.0, 1.0));
    let traces = vec![(joined(&channel.pinned), pinned), (joined(&channel.other), other.opacity(0.75))];
    plot(traces, range, 150., border)
}

/// The difference, from minus its largest size to it: zero is in the middle.
fn difference(columns: &Columns, color: Hsla, border: Hsla) -> AnyElement {
    let size = size_of(columns);
    let size = if size > 0.0 { size } else { 1.0 };
    plot(vec![(joined(columns), color)], (-size, size), 70., border)
}

/// `traces` drawn in a box `height` high, `range` from its bottom to its top.
fn plot(traces: Vec<(Columns, Hsla)>, (lo, hi): (f32, f32), height: f32, border: Hsla) -> AnyElement {
    let span = if hi > lo { hi - lo } else { 1.0 };
    div()
        .w_full()
        .h(px(height))
        .py_1()
        .rounded_md()
        .border_1()
        .border_color(border)
        .overflow_hidden()
        .child(
            canvas(
                |_, _, _| {},
                move |bounds, _, window, _| {
                    let y = |value: f32| bounds.origin.y + bounds.size.height * (1.0 - (value - lo) / span);
                    for (columns, color) in &traces {
                        let width = bounds.size.width / columns.len().max(1) as f32;
                        for (i, column) in columns.iter().enumerate() {
                            let Some([from, to]) = column else { continue };
                            let (top, bottom) = (y(*to), y(*from));
                            let origin = point(bounds.origin.x + width * i as f32, top);
                            // A line at least where a column has one value
                            let size = size(width, (bottom - top).max(px(1.)));
                            window.paint_quad(gpui_kit::fill(Bounds { origin, size }, *color));
                        }
                    }
                },
            )
            .size_full(),
        )
        .into_any_element()
}
