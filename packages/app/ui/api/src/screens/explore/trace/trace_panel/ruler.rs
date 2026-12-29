//! The level ruler: lines at the level and release of the Crossings op the view's chain ends with,
//! in every lane; dragging one sets that value.

use super::ticks::{Mark, paint};
use super::*;

/// How close (logical px) a press must be to a ruler line to grab it.
const RULER_GRAB: f32 = 5.0;

/// The level ruler: the Crossings op the view's chain ends with, drawn as lines at its level and
/// release in every lane; dragging one sets that value.
#[derive(Debug, Clone)]
pub(super) struct Ruler {
    /// Session view and op the values belong to.
    view: String,
    op: String,
    node: dspk_pipeline::Node,
    pub(super) level: f32,
    pub(super) release: f32,
    /// Lines on both sides of the baseline (`direction = both`).
    both: bool,
}

/// A ruler line being dragged: which one, and its value now.
#[derive(Debug, Clone, Copy)]
pub(super) struct RulerDrag {
    pub(super) release: bool,
    pub(super) value: f32,
}

/// A dragged ruler value rounded to 3 significant digits (what is typed in the inspector).
fn nice_value(v: f32) -> f32 {
    if v == 0.0 || !v.is_finite() {
        return 0.0;
    }
    let mag = 10f32.powf(v.abs().log10().floor() - 2.0);
    (v / mag).round() * mag
}

fn fmt_value(v: f32) -> String {
    let s = format!("{:.3}", v);
    s.trim_end_matches('0').trim_end_matches('.').to_string()
}

/// The lines of `level` and `release` (both sides of the baseline with `both`) in each of `lanes`
/// lanes; `k`: plot heights per signal unit.
fn lines_of(level: f32, release: f32, both: bool, lanes: usize, k: f32, color: Hsla) -> Vec<Mark> {
    let signs: &[f32] = if both { &[1.0, -1.0] } else { &[1.0] };
    let mut out = Vec::new();
    for lane in 0..lanes {
        let center = (lane as f32 + 0.5) / lanes as f32;
        for &s in signs {
            for (value, alpha, thick) in [(level, 0.95, 1.5), (release, 0.5, 1.0)] {
                if thick < 1.5 && (release - level).abs() <= f32::EPSILON {
                    continue;
                }
                let y = center - s * value * k;
                if (0.0..=1.0).contains(&y) {
                    out.push(Mark::line(y, thick, color.opacity(alpha)));
                }
            }
        }
    }
    out
}

impl TracePanel {
    /// The ruler of this view, when its chain ends with an enabled Crossings op (traces only).
    pub(super) fn ruler(&self, cx: &App) -> Option<Ruler> {
        let vm = self.vm.read(cx);
        if vm.view.kind != TimeViewKind::Traces {
            return None;
        }
        let s = vm.store().read(cx);
        let id = if vm.view.doc_view.is_empty() { s.doc.active()?.id.clone() } else { vm.view.doc_view.clone() };
        let v = s.doc.view(&id)?;
        let op = v.ops.iter().rev().find(|o| o.enabled)?;
        let dspk_pipeline::Node::Crossings { level, release, direction, .. } = &op.node else { return None };
        let both = *direction == dspk_pipeline::Direction::Both;
        let (level, release) =
            if both { (level.abs(), release.unwrap_or(*level).abs()) } else { (*level, release.unwrap_or(*level)) };
        Some(Ruler { view: id, op: op.id.clone(), node: op.node.clone(), level, release, both })
    }

    /// Pixels (physical) per signal unit in a lane, and the lane height (physical px).
    pub(super) fn lane_scale(&self, cx: &App) -> (f32, f32) {
        let v = &self.vm.read(cx).view;
        let h = v.canvas_height.max(1) as f32;
        let lanes = v.drawn_channels().len().max(1) as f32;
        let lane_h = h / lanes;
        (crate::screens::explore::trace::renderer::px_per_unit(lane_h, v.gain, v.amp_scale), lane_h)
    }

    /// The ruler line near plot height `fy` (fraction), if any: whether it is the release.
    pub(super) fn ruler_hit(&self, fy: f32, cx: &App) -> Option<bool> {
        let r = self.ruler(cx)?;
        if self.vm.read(cx).view.remove_dc {
            return None;
        }
        let (k, lane_h) = self.lane_scale(cx);
        let v = &self.vm.read(cx).view;
        let h = v.canvas_height.max(1) as f32;
        let y = fy * h;
        let lane = (y / lane_h).floor();
        let center = (lane + 0.5) * lane_h;
        let grab = RULER_GRAB * v.scale_factor;
        let signs: &[f32] = if r.both { &[1.0, -1.0] } else { &[1.0] };
        for &s in signs {
            if (center - s * r.level * k - y).abs() <= grab {
                return Some(false);
            }
            if (r.release - r.level).abs() > f32::EPSILON && (center - s * r.release * k - y).abs() <= grab {
                return Some(true);
            }
        }
        None
    }

    /// The value under plot height `fy` (fraction) in its lane (a magnitude when both sides count).
    pub(super) fn ruler_value(&self, fy: f32, cx: &App) -> f32 {
        let (k, lane_h) = self.lane_scale(cx);
        let y = fy * self.vm.read(cx).view.canvas_height.max(1) as f32;
        let center = ((y / lane_h).floor() + 0.5) * lane_h;
        let value = (center - y) / k.max(f32::MIN_POSITIVE);
        if self.ruler(cx).is_some_and(|r| r.both) { value.abs() } else { value }
    }

    /// A line released: one change (one undo step), the level and release kept in order.
    pub(super) fn set_from_ruler(&mut self, d: RulerDrag, cx: &mut Context<Self>) {
        let Some(r) = self.ruler(cx) else { return };
        let mut node = r.node.clone();
        if let dspk_pipeline::Node::Crossings { level, release, direction, .. } = &mut node {
            let falling = *direction == dspk_pipeline::Direction::Falling;
            let v = nice_value(d.value);
            if d.release {
                let below = if falling { v.max(*level) } else { v.min(level.abs()) };
                *release = Some(below);
            } else {
                *level = v;
                if let Some(rel) = release.as_mut() {
                    *rel = if falling { rel.max(v) } else { rel.min(v.abs()) };
                }
            }
        }
        let cmd = dspk_session::command::SessionCommand::SetOp { view: r.view, op: r.op, node };
        let _ = self.vm.read(cx).store().clone().update(cx, |s, cx| s.execute(cmd, cx));
    }

    /// The ruler's lines in every lane (or, with Remove DC on, a button to turn it off: lanes are
    /// then shifted by an offset the ruler can't know).
    pub(super) fn ruler_lines(&self, cx: &App) -> Vec<gpui_kit::AnyElement> {
        let Some(r) = self.ruler(cx) else { return Vec::new() };
        if self.vm.read(cx).view.events_only {
            return Vec::new();
        }
        let vm = self.vm.read(cx);
        let palette = vm.store().read(cx).palette();
        if vm.view.remove_dc {
            let vm_entity = self.vm.clone();
            return vec![
                div()
                    .id("ruler-dc")
                    .absolute()
                    .top(px(6.))
                    .left(px(8.))
                    .h(px(24.))
                    .px_2()
                    .flex()
                    .items_center()
                    .rounded(px(4.))
                    .bg(color(palette.background))
                    .text_xs()
                    .text_color(color(palette.text))
                    .cursor(CursorStyle::PointingHand)
                    .on_mouse_down(MouseButton::Left, move |_, _, cx| {
                        cx.stop_propagation();
                        vm_entity.update(cx, |vm, cx| vm.set_remove_dc(false, cx));
                    })
                    .child("Level ruler: turn off Remove DC")
                    .into_any_element(),
            ];
        }
        let (k, lane_h) = self.lane_scale(cx);
        let h = vm.view.canvas_height.max(1) as f32;
        let (mut level, mut release) = (r.level, r.release);
        if let Some(d) = self.ruler_drag {
            if d.release { release = d.value } else { level = d.value }
        }
        let amber = crate::ui::theme::tick_color(45.0, 1.0);
        let unit = vm.view.unit.clone();
        let lines = lines_of(level, release, r.both, vm.view.drawn_channels().len(), k / h, amber);
        // The values, once, at the top lane's line
        let mut text = if (release - level).abs() > f32::EPSILON {
            format!("level {} · release {} {unit}", fmt_value(level), fmt_value(release))
        } else {
            format!("level {} {unit}", fmt_value(level))
        };
        if let Some((_, events)) = &vm.live {
            text.push_str(&format!(" · {} event{} here", events.len(), if events.len() == 1 { "" } else { "s" }));
        }
        let y0 = ((0.5 * lane_h - level * k) / h).clamp(0.0, 0.95);
        let label = div()
            .absolute()
            .left(px(8.))
            .top(relative(y0))
            .mt(px(-18.))
            .px_1()
            .rounded(px(3.))
            .bg(color(palette.background))
            .text_xs()
            .text_color(amber)
            .child(text)
            .into_any_element();
        vec![paint(lines), label]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dragged_ruler_values_are_rounded_to_three_digits() {
        assert_eq!(nice_value(52.3456), 52.3);
        assert!((nice_value(0.012345) - 0.0123).abs() < 1e-7);
        assert_eq!(nice_value(-1234.5), -1230.0);
        assert_eq!(nice_value(0.0), 0.0);
        assert_eq!(fmt_value(50.0), "50");
        assert_eq!(fmt_value(0.125), "0.125");
    }

    #[test]
    fn a_ruler_line_is_drawn_in_every_lane_it_fits_in() {
        let color = gpui_kit::hsla(0.0, 1.0, 0.5, 1.0);
        // Level = release: one line per lane
        assert_eq!(lines_of(1.0, 1.0, false, 4, 0.01, color).len(), 4);
        // Level and release, on both sides
        assert_eq!(lines_of(2.0, 1.0, true, 4, 0.01, color).len(), 16);
        // Off the plot (the first lane's line is above it)
        assert_eq!(lines_of(20.0, 20.0, false, 4, 0.01, color).len(), 3);
    }
}
