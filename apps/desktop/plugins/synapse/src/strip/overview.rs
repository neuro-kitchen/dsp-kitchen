//! The overview under the strip: the whole recording, the window as a frame, the focused units'
//! spikes as ticks; a click moves the window there.

use super::*;

impl BottomStrip {
    /// Jumps the window's centre to the overview position under the pointer.
    pub(super) fn on_overview(&mut self, x: Pixels, cx: &mut Context<Self>) {
        let b = self.overview.get();
        let f = ((x - b.origin.x).as_f32() / b.size.width.as_f32().max(1.0)).clamp(0.0, 1.0) as f64;
        let s = self.store.read(cx);
        let Some((_, ds, _)) = view_signal(s) else { return };
        let total = ds.total_samples as f64 / ds.sample_rate;
        let t = ds.start_time_sec + f * total;
        let win = s.timeline.visible_window_sec;
        self.store.update(cx, |s, cx| s.set_window(t - win / 2.0, t + win / 2.0, cx));
    }

    pub(super) fn overview(&self, cx: &mut Context<Self>) -> impl IntoElement + use<> {
        let s = self.store.read(cx);
        let t = cx.theme();
        let (bar, frame) = (t.muted, t.primary);
        let ds = view_signal(s).map(|v| v.1);
        let total = ds.as_ref().map_or(1.0, |d| d.total_samples as f64 / d.sample_rate).max(1e-9);
        let start = ds.as_ref().map_or(0.0, |d| d.start_time_sec);
        let (w0, win) = (s.timeline.window_start_sec, s.timeline.visible_window_sec);
        let span = (((w0 - start) / total) as f32, ((w0 + win - start) / total) as f32);
        // Ticks of the followed units: (fraction, colour)
        let mut ticks: Vec<(f32, gpui_kit::Hsla)> = Vec::new();
        if let Some(sorting) = state(cx).and_then(|st| st.read(cx).active_sorting(cx)) {
            let palette = s.palette();
            for &u in self.units.iter().take(8) {
                let times = sorting.unit_times(u);
                let step = (times.len() / TICKS_PER_UNIT).max(1);
                let c = color(palette.instance(u as u64));
                ticks.extend(times.iter().step_by(step).map(|&t| ((t as f64 / sorting.sample_rate / total) as f32, c)));
            }
        }
        let cell = self.overview.clone();
        let (me, me2) = (cx.entity().downgrade(), cx.entity().downgrade());
        div()
            .id("strip-overview")
            .h(px(OVERVIEW_H))
            .flex_none()
            .mx_2()
            .mb_1()
            .cursor_pointer()
            .on_mouse_down(MouseButton::Left, move |e, _, cx| {
                let _ = me.update(cx, |s, cx| s.on_overview(e.position.x, cx));
            })
            .on_mouse_move(move |e, _, cx| {
                if e.pressed_button == Some(MouseButton::Left) {
                    let _ = me2.update(cx, |s, cx| s.on_overview(e.position.x, cx));
                }
            })
            .child(
                canvas(
                    move |b, _, _| cell.set(b),
                    move |b, _, window, _| {
                        let (x0, y0, w, h) = (b.origin.x, b.origin.y, b.size.width.as_f32(), b.size.height.as_f32());
                        window.paint_quad(fill(b, bar.opacity(0.5)));
                        for (f, c) in &ticks {
                            window.paint_quad(fill(
                                Bounds {
                                    origin: point(x0 + px(f * w), y0 + px(3.0)),
                                    size: size(px(1.0), px(h - 6.0)),
                                },
                                c.opacity(0.8),
                            ));
                        }
                        let (a, z) = (span.0.clamp(0.0, 1.0) * w, span.1.clamp(0.0, 1.0) * w);
                        let r = Bounds { origin: point(x0 + px(a), y0), size: size(px((z - a).max(3.0)), px(h)) };
                        window.paint_quad(fill(r, frame.opacity(0.28)));
                    },
                )
                .size_full(),
            )
    }
}
