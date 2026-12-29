//! Events over the traces: the visible event sets and the live events of the window, painted as
//! quads in one canvas. Which ticks show is worked out by plain functions ([`ticks_in`],
//! [`live_marks`]).

use std::collections::HashMap;

use super::*;
use crate::data::events::Event;

/// Most ticks drawn at once (a zoomed-out view of a dense set shows the first ones).
const MAX_TICKS: usize = 4000;

/// A length along the plot: a fraction of it plus logical px.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Len(f32, f32);

impl Len {
    fn of(self, whole: Pixels) -> Pixels {
        whole * self.0 + px(self.1)
    }
}

/// A filled rectangle over the plot.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Mark {
    x: Len,
    y: Len,
    w: Len,
    h: Len,
    color: Hsla,
}

impl Mark {
    /// A tick `width` px wide centred at `x`, from `top` over `height` (fractions of the plot).
    fn tick(x: f32, width: f32, top: f32, height: f32, color: Hsla) -> Self {
        Self { x: Len(x, -width / 2.0), y: Len(top, 0.0), w: Len(0.0, width), h: Len(height, 0.0), color }
    }

    /// A line across the plot, `thick` px, centred at height `y`.
    pub(super) fn line(y: f32, thick: f32, color: Hsla) -> Self {
        Self { x: Len(0.0, 0.0), y: Len(y, -thick / 2.0), w: Len(1.0, 0.0), h: Len(0.0, thick), color }
    }
}

/// `marks` over the plot, in order, as one element.
pub(super) fn paint(marks: Vec<Mark>) -> gpui_kit::AnyElement {
    canvas(
        |_, _, _| {},
        move |plot, _, window, _| {
            let (w, h) = (plot.size.width, plot.size.height);
            for m in &marks {
                let bounds = Bounds {
                    origin: point(plot.origin.x + m.x.of(w), plot.origin.y + m.y.of(h)),
                    size: size(m.w.of(w), m.h.of(h)),
                };
                window.paint_quad(gpui_kit::fill(bounds, m.color));
            }
        },
    )
    .absolute()
    .top_0()
    .left_0()
    .size_full()
    .into_any_element()
}

/// The lane of each channel drawn.
struct Lanes {
    of: HashMap<usize, usize>,
    count: f32,
}

impl Lanes {
    fn new(drawn: &[usize]) -> Self {
        let mut of = HashMap::with_capacity(drawn.len());
        for (lane, &channel) in drawn.iter().enumerate() {
            of.entry(channel).or_insert(lane);
        }
        Self { of, count: drawn.len().max(1) as f32 }
    }

    fn lane(&self, channel: u32) -> Option<f32> {
        self.of.get(&(channel as usize)).map(|&l| l as f32)
    }
}

/// The time window shown (s).
#[derive(Debug, Clone, Copy)]
struct Span {
    start: f64,
    len: f64,
}

impl Span {
    fn frac(self, t: f64) -> f32 {
        ((t - self.start) / self.len) as f32
    }
}

/// A tick of an event set: where in the window, in which lane, and whether it marks an offset.
#[derive(Debug, Clone, Copy, PartialEq)]
struct TickAt {
    x: f32,
    lane: f32,
    offset: bool,
}

/// The first `room` ticks of `events` (sorted by onset) in the window: the onsets, then with
/// `offsets` the ends. `longest`: the longest event (s), so an event that began before the window
/// and ends in it is found without going through all of them.
fn ticks_in(events: &[Event], longest: f64, offsets: bool, lanes: &Lanes, span: Span, room: usize) -> Vec<TickAt> {
    let at = |t: f64, channel: u32, offset: bool| {
        let (x, lane) = (span.frac(t), lanes.lane(channel)?);
        (0.0..=1.0).contains(&x).then_some(TickAt { x, lane, offset })
    };
    let until = |from: f64| {
        let first = events.partition_point(|e| e.onset_s < from);
        events[first..].iter().take_while(move |e| e.onset_s <= span.start + span.len)
    };
    let onsets = until(span.start).filter_map(|e| at(e.onset_s, e.channel, false));
    // A little earlier than the longest event says: its length is a rounded difference
    let ends = until(span.start - longest - 1e-6)
        .filter(|_| offsets)
        .filter_map(|e| at(e.offset_s.filter(|&o| o >= span.start)?, e.channel, true));
    onsets.chain(ends).take(room).collect()
}

/// The live events: a tick at each onset and a faint band to its offset.
fn live_marks(events: &[Event], lanes: &Lanes, span: Span, color: Hsla) -> Vec<Mark> {
    let h = 1.0 / lanes.count;
    let mut out = Vec::new();
    for e in events.iter().take(MAX_TICKS) {
        let Some(lane) = lanes.lane(e.channel) else { continue };
        let x = span.frac(e.onset_s);
        let (top, height) = (lane / lanes.count + 0.1 * h, 0.8 * h);
        if let Some(off) = e.offset_s {
            let (x0, x1) = (x.max(0.0), span.frac(off).min(1.0));
            if x1 > x {
                out.push(Mark {
                    x: Len(x0, 0.0),
                    y: Len(top, 0.0),
                    w: Len(x1 - x0, 0.0),
                    h: Len(height, 0.0),
                    color: color.opacity(0.10),
                });
            }
        }
        if (0.0..=1.0).contains(&x) {
            out.push(Mark::tick(x, 2.0, top, height, color.opacity(0.95)));
        }
    }
    out
}

impl TracePanel {
    /// The events over the traces: the visible event sets of the open recording, then the live
    /// events of the window, or why there are none.
    pub(super) fn event_overlays(&self, cx: &App) -> Vec<gpui_kit::AnyElement> {
        let vm = self.vm.read(cx);
        if !vm.view.events {
            return Vec::new();
        }
        let tl = &vm.store().read(cx).timeline;
        let span = Span { start: tl.window_start_sec, len: tl.visible_window_sec.max(1e-9) };
        let lanes = Lanes::new(vm.view.drawn_channels());
        let mut marks = self.set_marks(&lanes, span, cx);
        let live = !vm.view.remove_dc || vm.view.events_only;
        if live
            && vm.live_note.is_none()
            && let Some((_, events)) = &vm.live
        {
            marks.extend(live_marks(events, &lanes, span, crate::ui::theme::tick_color(45.0, 1.0)));
        }
        let mut out = Vec::new();
        if !marks.is_empty() {
            out.push(paint(marks));
        }
        out.extend(vm.live_note.as_ref().filter(|_| live).map(|note| self.live_note(note, cx)));
        out
    }

    /// The visible event sets of the open recording: onsets (and offsets, fainter, when the set
    /// shows them) inside the window, in the lane of their channel.
    fn set_marks(&self, lanes: &Lanes, span: Span, cx: &App) -> Vec<Mark> {
        let vm = self.vm.read(cx);
        let store = vm.store().read(cx);
        let mut out = Vec::new();
        if vm.view.kind != TimeViewKind::Traces {
            return out;
        }
        let Some(rec) = store.recording.as_ref().and_then(|r| r.path.as_ref()) else { return out };
        for set in store.doc.event_sets.iter().filter(|s| s.visible && &s.recording == rec) {
            let Some(events) = store.events_of(set) else { continue };
            let longest = store.longest_event(set);
            let height = set.tick_height / lanes.count;
            let (onset, end) =
                (crate::ui::theme::tick_color(set.hue, 1.0), crate::ui::theme::tick_color(set.hue, 0.45));
            let ticks = ticks_in(&events, longest, set.show_offsets, lanes, span, MAX_TICKS - out.len());
            out.extend(ticks.into_iter().map(|t| {
                let top = (t.lane + 0.5) / lanes.count - height / 2.0;
                Mark::tick(t.x, set.tick_width, top, height, if t.offset { end } else { onset })
            }));
        }
        out
    }

    fn live_note(&self, note: &str, cx: &App) -> gpui_kit::AnyElement {
        let palette = self.vm.read(cx).store().read(cx).palette();
        div()
            .absolute()
            .top(px(6.))
            .right(px(8.))
            .h(px(24.))
            .px_2()
            .flex()
            .items_center()
            .rounded(px(4.))
            .bg(color(palette.background))
            .text_xs()
            .text_color(color(palette.text))
            .child(format!("Live events: {note}"))
            .into_any_element()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn event(channel: u32, onset_s: f64, offset_s: Option<f64>) -> Event {
        Event { channel, onset_s, offset_s, peak_value: 0.0 }
    }

    /// Going through every event, as a check of the bounded search.
    fn by_hand(events: &[Event], drawn: &[usize], span: Span) -> Vec<TickAt> {
        let tick = |t: f64, c: u32, offset: bool| {
            let lane = drawn.iter().position(|&d| d == c as usize)? as f32;
            let x = span.frac(t);
            (0.0..=1.0).contains(&x).then_some(TickAt { x, lane, offset })
        };
        let onsets = events.iter().filter_map(|e| tick(e.onset_s, e.channel, false));
        let ends = events.iter().filter_map(|e| tick(e.offset_s?, e.channel, true));
        onsets.chain(ends).collect()
    }

    #[test]
    fn ticks_are_the_onsets_and_offsets_in_the_window() {
        // One event a second on channels 0–3, each longer than the last 7
        let events: Vec<Event> =
            (0..200).map(|i| event(i % 4, i as f64, Some(i as f64 + 0.3 * (i % 8) as f64))).collect();
        let longest = 0.3 * 7.0;
        let drawn = [2, 0, 3];
        let lanes = Lanes::new(&drawn);
        for start in [0.0, 0.5, 42.0, 99.9, 198.0, 500.0] {
            let span = Span { start, len: 10.0 };
            let got = ticks_in(&events, longest, true, &lanes, span, MAX_TICKS);
            assert_eq!(got, by_hand(&events, &drawn, span), "window at {start}");
            assert!(ticks_in(&events, longest, false, &lanes, span, MAX_TICKS).iter().all(|t| !t.offset));
        }
    }

    #[test]
    fn an_event_that_began_before_the_window_shows_its_end() {
        let events = [event(0, 1.0, Some(9.0)), event(0, 2.0, None), event(0, 20.0, Some(21.0))];
        let lanes = Lanes::new(&[0]);
        let ticks = ticks_in(&events, 8.0, true, &lanes, Span { start: 8.0, len: 2.0 }, MAX_TICKS);
        assert_eq!(ticks, [TickAt { x: 0.5, lane: 0.0, offset: true }]);
    }

    #[test]
    fn the_first_ticks_fill_the_room() {
        let events: Vec<Event> = (0..100).map(|i| event(0, i as f64 * 0.01, Some(i as f64 * 0.01 + 0.005))).collect();
        let ticks = ticks_in(&events, 0.005, true, &Lanes::new(&[0]), Span { start: 0.0, len: 2.0 }, 120);
        assert_eq!(ticks.len(), 120);
        assert_eq!(ticks.iter().filter(|t| t.offset).count(), 20, "every onset first");
    }

    #[test]
    fn a_live_event_is_a_band_and_a_tick() {
        let color = gpui_kit::hsla(0.1, 1.0, 0.5, 1.0);
        let lanes = Lanes::new(&[5, 6]);
        let span = Span { start: 10.0, len: 10.0 };
        // Whole, begun before the window (no tick), on a channel not drawn, without an end
        let events =
            [event(5, 12.0, Some(13.0)), event(6, 9.0, Some(11.0)), event(7, 12.0, Some(13.0)), event(6, 15.0, None)];
        let marks = live_marks(&events, &lanes, span, color);
        assert_eq!(marks.len(), 4);
        assert_eq!((marks[2].x, marks[2].w), (Len(0.0, 0.0), Len(0.1, 0.0)), "the band starts at the plot's edge");
        assert_eq!(marks[1].w, Len(0.0, 2.0));
    }

    #[test]
    fn a_channel_drawn_twice_keeps_its_first_lane() {
        let lanes = Lanes::new(&[4, 9, 4]);
        assert_eq!((lanes.lane(4), lanes.lane(9), lanes.lane(1)), (Some(0.0), Some(1.0), None));
    }
}
