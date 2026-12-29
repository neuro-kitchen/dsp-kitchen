//! The strip as drawn: its header (traces / raster, previous / next spike), the trace view, the
//! overview; closed, only the header.

use super::*;

impl Render for BottomStrip {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let t = cx.theme();
        let (muted, border, bg) = (t.muted_foreground, t.border, t.background);
        let (w0, win) = {
            let tl = &self.store.read(cx).timeline;
            (tl.window_start_sec, tl.visible_window_sec)
        };
        let me = cx.entity().downgrade();
        let traces_btn = {
            let me = me.clone();
            Button::new("strip-traces")
                .ghost()
                .small()
                .label("Traces")
                .tooltip("Toggle traces (click both Traces and Raster to stack Raster above Traces)")
                .selected(self.show_traces)
                .on_click(move |_, _, cx| {
                    let _ = me.update(cx, |s, cx| s.toggle_traces(cx));
                })
        };
        let raster_btn = {
            let me = me.clone();
            Button::new("strip-raster")
                .ghost()
                .small()
                .label("Raster")
                .tooltip("Toggle spike raster (stacks above Traces when both are active)")
                .selected(self.show_raster)
                .on_click(move |_, _, cx| {
                    let _ = me.update(cx, |s, cx| s.toggle_raster(cx));
                })
        };
        let act = |id: &'static str,
                   icon: IconName,
                   tip: &'static str,
                   f: fn(&mut BottomStrip, &mut Context<BottomStrip>)| {
            let me = me.clone();
            icon_button(id, icon, tip).small().on_click(move |_, _, cx| {
                let _ = me.update(cx, |s, cx| f(s, cx));
            })
        };
        // The units' channels, when none is in the open recording (a sorting of another one)
        let recording_channels = self.store.read(cx).sources().map(|s| s.default_entry().channels);
        let absent = recording_channels.filter(|&n| !self.channels.is_empty() && self.channels.iter().all(|&c| c >= n));
        let focus = match self.units.len() {
            _ if absent.is_some() => {
                let list: Vec<String> = self.channels.iter().take(4).map(|c| c.to_string()).collect();
                format!(
                    "Channels {} are not in this recording ({} channels)",
                    list.join(", "),
                    absent.unwrap_or_default()
                )
            }
            0 => "Shown channels · every unit".to_string(),
            1 => format!("{} channels of the unit · its spikes coloured", self.channels.len().min(MAX_CHANNELS)),
            n => format!("{} channels · {n} units' spikes coloured", self.channels.len().min(MAX_CHANNELS)),
        };
        let mut header = h_flex()
            .h(px(HEADER_H))
            .flex_none()
            .px_2()
            .gap_1()
            .items_center()
            .border_b_1()
            .border_color(border)
            .child(traces_btn)
            .child(raster_btn)
            .child(div().w(px(1.)).h(px(16.)).bg(border).mx_1())
            .child(act("strip-prev", IconName::ChevronLeft, "The lead unit's previous spike", |s, cx| {
                s.step_spike(false, cx)
            }))
            .child(act("strip-next", IconName::ChevronRight, "The lead unit's next spike", |s, cx| {
                s.step_spike(true, cx)
            }))
            .child(div().flex_none().text_xs().text_color(muted).child(format!("{w0:.3} s · {}", duration(win))));
        if self.show_raster {
            let (tw, th) = {
                let v = &self.raster_vm.read(cx).view;
                (v.raster_tick_w, v.raster_tick_h)
            };
            let (vw1, vw2, vh1, vh2) =
                (self.raster_vm.clone(), self.raster_vm.clone(), self.raster_vm.clone(), self.raster_vm.clone());
            header = header
                .child(div().w(px(1.)).h(px(16.)).bg(border).mx_1())
                .child(div().text_xs().text_color(muted).child(format!("W {tw:.1}")))
                .child(
                    icon_button("strip-tw-down", IconName::Minus, "Narrower raster ticks")
                        .xsmall()
                        .on_click(move |_, _, cx| vw1.update(cx, |vm, cx| vm.set_raster_tick_w(tw - 0.5, cx))),
                )
                .child(
                    icon_button("strip-tw-up", IconName::Plus, "Wider raster ticks")
                        .xsmall()
                        .on_click(move |_, _, cx| vw2.update(cx, |vm, cx| vm.set_raster_tick_w(tw + 0.5, cx))),
                )
                .child(div().text_xs().text_color(muted).ml_1().child(format!("H {:.0}%", th * 100.0)))
                .child(
                    icon_button("strip-th-down", IconName::Minus, "Shorter raster ticks")
                        .xsmall()
                        .on_click(move |_, _, cx| vh1.update(cx, |vm, cx| vm.set_raster_tick_h(th - 0.1, cx))),
                )
                .child(
                    icon_button("strip-th-up", IconName::Plus, "Taller raster ticks")
                        .xsmall()
                        .on_click(move |_, _, cx| vh2.update(cx, |vm, cx| vm.set_raster_tick_h(th + 0.1, cx))),
                );
        }
        let header = header
            .child(div().flex_1().min_w_0().truncate().text_xs().text_color(muted).text_right().child(focus))
            .child(act(
                "strip-toggle",
                if self.open { IconName::ChevronDown } else { IconName::ChevronUp },
                if self.open { "Minimise" } else { "Show the traces" },
                |s, cx| s.toggle_open(cx),
            ));
        if !self.open {
            // A card on the workspace's chrome (kitchen-ui panes)
            return v_flex()
                .id("bottom-strip")
                .w_full()
                .h(px(HEADER_H))
                .flex_none()
                .rounded(px(RADIUS_LG))
                .overflow_hidden()
                .bg(bg)
                .child(header);
        }
        let height = self.store.read(cx).panel_width("strip.height", STRIP_H);
        // When both Traces and Raster are toggled on, stack Raster compactly on top (~30%) above Traces (~70%)
        let body: gpui_kit::AnyElement = match (self.show_raster, self.show_traces) {
            (true, true) => {
                let raster_h = ((height - HEADER_H - OVERVIEW_H) * 0.30).clamp(44.0, 120.0);
                v_flex()
                    .flex_1()
                    .min_h_0()
                    .child(div().h(px(raster_h)).w_full().flex_none().child(self.raster_panel.clone()))
                    .child(div().h(px(1.)).w_full().flex_none().bg(border))
                    .child(div().flex_1().min_h_0().child(self.panel.clone()))
                    .into_any_element()
            }
            (true, false) => div().flex_1().min_h_0().child(self.raster_panel.clone()).into_any_element(),
            (_, _) => div().flex_1().min_h_0().child(self.panel.clone()).into_any_element(),
        };
        v_flex()
            .id("bottom-strip")
            .relative()
            .w_full()
            .h(px(height))
            .flex_none()
            .rounded(px(RADIUS_LG))
            .overflow_hidden()
            .bg(bg)
            .child(header)
            .child(body)
            .child(self.overview(cx))
            // The workspace's padding is under the strip
            .child(pane_edge("strip.height", PaneSide::Bottom, PANE_GAP))
    }
}
