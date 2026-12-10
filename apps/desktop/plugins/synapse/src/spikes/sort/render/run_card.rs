//! The Run card while a sorter runs (plan 66 row 4): its stages (done, running, still to come),
//! the running stage's bar and the whole run's, elapsed and time left, Cancel, and Show log (the
//! program's last lines). Redraws every second.

use super::cards::{card, line};
use super::*;

impl SortingWorkspace {
    pub(super) fn run_card(&mut self, fraction: Option<f32>, stage: String, cx: &mut Context<Self>) -> AnyElement {
        if !self.ticking {
            self.ticking = true;
            cx.spawn(async move |this, cx| {
                cx.background_executor().timer(std::time::Duration::from_secs(1)).await;
                let _ = this.update(cx, |w, cx| {
                    w.ticking = false;
                    cx.notify();
                });
            })
            .detach();
        }
        let (secs, left, stages, steps, stage_f, log) = match self.store.read(cx).job.as_ref() {
            Some(j) => (
                j.started.elapsed().as_secs(),
                j.seconds_left(),
                j.stages.clone(),
                j.steps,
                j.stage_fraction(),
                if self.show_log { j.log.iter().cloned().collect::<Vec<_>>() } else { Vec::new() },
            ),
            None => (0, None, Vec::new(), 0, None, Vec::new()),
        };
        let n = crate::spikes::runs::runs(&self.store, cx).len() + 1;
        let t = cx.theme();
        let (track, fill, muted, ok) = (t.border, t.primary, t.muted_foreground, t.success);
        let bar =
            |f: Option<f32>, h: f32| {
                div().h(px(h)).w_full().rounded_full().bg(track).child(
                    div().h_full().rounded_full().bg(fill).w(gpui_kit::relative(f.unwrap_or(0.0).clamp(0.0, 1.0))),
                )
            };
        let clock = |s: u64| format!("{:02}:{:02}", s / 60, s % 60);
        let mut c = card(format!("RUN {n}"), cx).child(bar(fraction, 4.));
        if stages.is_empty() {
            c = c.child(line("Stage", if stage.is_empty() { "starting".to_string() } else { stage }, cx));
        } else {
            // Stages: ✓ done, ● running (its own bar), and how many are still to come
            let at = stages.len();
            let mut list = v_flex().gap_1();
            for (i, name) in stages.iter().enumerate() {
                let running = i + 1 == at;
                let mark = if running { "●" } else { "✓" };
                let mut r = h_flex()
                    .gap_2()
                    .text_xs()
                    .child(div().w(px(12.)).text_color(if running { fill } else { ok }).child(mark))
                    .child(div().flex_1().min_w_0().truncate().child(name.clone()));
                if running {
                    r = r.child(div().w(px(70.)).child(bar(stage_f, 3.)));
                }
                list = list.child(r);
            }
            if steps > at {
                let more = steps - at;
                list = list.child(
                    div()
                        .text_xs()
                        .text_color(muted)
                        .child(format!("{more} more stage{}", if more == 1 { "" } else { "s" })),
                );
            }
            c = c.child(list);
        }
        c = c
            .child(line("Done", fraction.map_or("—".to_string(), |f| format!("{:.0} %", f * 100.0)), cx))
            .child(line("Elapsed", clock(secs), cx))
            .child(line("Time left", left.map_or("estimating…".to_string(), |s| format!("about {}", clock(s))), cx));
        let store = self.store.clone();
        let me = cx.entity().downgrade();
        let shown = self.show_log;
        c = c.child(
            h_flex()
                .gap_2()
                .child(
                    Button::new("sorting-cancel")
                        .outline()
                        .small()
                        .label("Cancel")
                        .on_click(move |_, _, cx| store.update(cx, |s, cx| s.cancel_job(cx))),
                )
                .child(
                    Button::new("sorting-log")
                        .ghost()
                        .small()
                        .label(if shown { "Hide log" } else { "Show log" })
                        .on_click(move |_, _, cx| {
                            let _ = me.update(cx, |w, cx| {
                                w.show_log = !w.show_log;
                                cx.notify();
                            });
                        }),
                ),
        );
        if shown {
            let text = if log.is_empty() { "No lines yet.".to_string() } else { log.join("\n") };
            c = c.child(
                div()
                    .id("sorting-log-lines")
                    .max_h(px(220.))
                    .overflow_y_scroll()
                    .p_2()
                    .rounded(px(RADIUS_LG))
                    .bg(t.muted)
                    .text_xs()
                    .font_family(kitchen_ui::theme::fonts::MONO)
                    .child(text),
            );
        }
        c.into_any_element()
    }
}
