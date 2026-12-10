use super::*;

// ----------------------------------------------------------------------------
// View settings
// ----------------------------------------------------------------------------

pub struct SettingsPanel {
    explore: Entity<ExploreVm>,
    dock: DockToggle,
    focus: FocusHandle,
    _focused: Option<Subscription>,
    _subs: Vec<Subscription>,
}

side_panel!(SettingsPanel, "dspk-app.view-settings", "Display");

/// Reusable `Processed | Raw` toggle buttons shared by Inspector and Processing.
pub(crate) fn show_raw_processed_buttons(
    id_prefix: &'static str,
    store: &Entity<Store>,
    cx: &App,
) -> Option<gpui_kit::AnyElement> {
    let view = store.read(cx).active_view()?.clone();
    let show = |which: dspk_session::session::Show, text: &'static str| {
        let (store, id, display) = (store.clone(), view.id.clone(), view.display.clone());
        Button::new(SharedString::from(format!("{id_prefix}-{text}")))
            .xsmall()
            .label(text)
            .map(|b| if display.show == which { b.primary() } else { b.ghost() })
            .on_click(move |_, _, cx| {
                let display = dspk_session::session::DisplayDoc { show: which, ..display.clone() };
                let _ = store.update(cx, |s, cx| {
                    s.execute(dspk_session::command::SessionCommand::SetDisplay { view: id.clone(), display }, cx)
                });
            })
    };
    Some(
        h_flex()
            .gap_1()
            .child(show(dspk_session::session::Show::Processed, "Processed"))
            .child(show(dspk_session::session::Show::Raw, "Raw"))
            .into_any_element(),
    )
}

/// Reusable View-kind selector (`Traces`, `Spikes`, `Raster`, `Heatmap`) shared by Inspector and Processing.
pub(crate) fn view_kind_selector(
    id_prefix: &'static str,
    vm: &Entity<crate::screens::explore::TraceVm>,
    cx: &App,
) -> gpui_kit::AnyElement {
    let v = vm.read(cx).view.clone();
    let traces = v.kind == TimeViewKind::Traces;
    let layer = |suffix: &'static str,
                 icon: gpui_kit::assets::IconName,
                 label: &'static str,
                 tip: &'static str,
                 on: bool,
                 kind: TimeViewKind,
                 spikes: bool| {
        let vm = vm.clone();
        Button::new(SharedString::from(format!("{id_prefix}-{suffix}")))
            .xsmall()
            .icon(icon)
            .label(label)
            .tooltip(tip)
            .map(|b| if on { b.primary() } else { b.ghost() })
            .on_click(move |_, _, cx| {
                vm.update(cx, |vm, cx| {
                    vm.set_kind(kind, cx);
                    if kind == TimeViewKind::Traces {
                        vm.set_spikes(spikes, cx);
                    }
                })
            })
    };
    let (has_spikes, has_units) = {
        let vm_ref = vm.read(cx);
        let store = vm_ref.store().read(cx);
        let layers = vm_ref.shown_view(store).map(|sv| crate::plugin::layers(store, sv, cx)).unwrap_or_default();
        let events = store.recording.as_ref().is_some_and(|r| !r.events.is_empty());
        (layers.spikes || events, layers.units)
    };
    h_flex()
        .gap_1()
        .flex_wrap()
        .child(layer(
            "traces",
            gpui_kit::assets::IconName::AudioWaveform,
            "Traces",
            "The traces alone",
            traces && !(v.spikes && has_spikes),
            TimeViewKind::Traces,
            false,
        ))
        .when(has_spikes, |row| {
            row.child(layer(
                "spikes",
                gpui_kit::assets::IconName::Activity,
                "Spikes",
                "Traces faint, each spike in its unit's colour",
                traces && v.spikes,
                TimeViewKind::Traces,
                true,
            ))
        })
        .when(has_units || v.kind == TimeViewKind::Raster, |row| {
            row.child(layer(
                "raster",
                gpui_kit::assets::IconName::GitCommitVertical,
                "Raster",
                "Spike times, one row per unit",
                v.kind == TimeViewKind::Raster,
                TimeViewKind::Raster,
                false,
            ))
        })
        .child(layer(
            "heatmap",
            gpui_kit::assets::IconName::Flame,
            "Heatmap",
            "Every channel as a row, colour = amplitude",
            v.kind == TimeViewKind::Heatmap,
            TimeViewKind::Heatmap,
            false,
        ))
        .into_any_element()
}

impl SettingsPanel {
    pub fn new(explore: Entity<ExploreVm>, dock: DockToggle, cx: &mut Context<Self>) -> Self {
        let subs = vec![cx.subscribe(&explore, |this, _, e: &ExploreEvent, cx| {
            if matches!(e, ExploreEvent::Focus | ExploreEvent::Reset(_)) {
                this.follow(cx);
            }
        })];
        let mut this = Self { explore, dock, focus: cx.focus_handle(), _focused: None, _subs: subs };
        this.follow(cx);
        this
    }

    /// Re-renders with the focused view.
    fn follow(&mut self, cx: &mut Context<Self>) {
        self._focused = self.explore.read(cx).focused.clone().map(|vm| cx.observe(&vm, |_, _, cx| cx.notify()));
        cx.notify();
    }
}

impl SettingsPanel {
    fn header_extra(&self, _: &App) -> Option<gpui_kit::AnyElement> {
        None
    }

    fn body(&mut self, window: &mut Window, cx: &mut Context<Self>) -> gpui_kit::AnyElement {
        let sections = self.sections(window, cx);
        v_flex()
            .id("settings-panel")
            .test_support()
            .size_full()
            .gap_4()
            .p_3()
            .overflow_y_scroll()
            .children(sections)
            .into_any_element()
    }

    /// The focused view: its title, its source (picked here only, with what the source is), and
    /// how it is drawn: the Inspector's upper half.
    pub fn sections(&mut self, _: &mut Window, cx: &mut Context<Self>) -> Vec<gpui_kit::AnyElement> {
        let muted = cx.theme().muted_foreground;
        let Some(vm) = self.explore.read(cx).focused.clone() else {
            return vec![div().text_sm().text_color(muted).child("Click a view to inspect it here, or a recording's source (Timeline → Recordings) for what it holds.").into_any_element()];
        };
        let v = vm.read(cx).view.clone();
        let sources = vm.read(cx).store().read(cx).sources().cloned();
        let traces = v.kind == TimeViewKind::Traces;

        let kind = view_kind_selector("kind", &vm, cx);
        let color_by = {
            let vm = vm.clone();
            let names: Vec<SharedString> = ColorBy::ALL.iter().map(|c| SharedString::from(c.name())).collect();
            let sel = ColorBy::ALL.iter().position(|c| *c == v.color_by);
            MenuSelect::new("color-by", names, sel, move |i, _, cx| {
                vm.update(cx, |vm, cx| vm.set_color_by(ColorBy::ALL[i], cx))
            })
        };

        let source = sources.as_ref().map(|ss| {
            let names: Vec<SharedString> = ss.entries().iter().map(|e| e.summary().into()).collect();
            let ids: Vec<String> = ss.entries().iter().map(|e| e.id.clone()).collect();
            let selected = ids.iter().position(|id| *id == v.source);
            let vm = vm.clone();
            MenuSelect::new("view-source", names, selected, move |i, _, cx| {
                let id = ids[i].clone();
                vm.update(cx, |vm, cx| vm.set_source(&id, cx));
            })
        });

        let stepper = |id: &'static str,
                       value: String,
                       tip_down: &'static str,
                       tip_up: &'static str,
                       down: Rc<dyn Fn(&mut App)>,
                       up: Rc<dyn Fn(&mut App)>| {
            h_flex()
                .gap_1()
                .child(
                    icon_button(SharedString::from(format!("{id}-down")), IconName::Minus, tip_down)
                        .on_click(move |_, _, cx| down(cx)),
                )
                .child(div().min_w(px(64.)).flex().justify_center().text_sm().child(value))
                .child(
                    icon_button(SharedString::from(format!("{id}-up")), IconName::Plus, tip_up)
                        .on_click(move |_, _, cx| up(cx)),
                )
        };
        // Channels: compact page/range controls (replaces the 3-stepper Start / End / Step wall)
        let total = sources.as_ref().map_or(0, |ss| ss.entry(&v.source).channels);
        let drawn: Vec<usize> = v.drawn_channels().to_vec();
        let (start, end, step, is_slice) = slice_of(&drawn, total);
        let apply = {
            let vm = vm.clone();
            Rc::new(move |cx: &mut App, start: usize, end: usize, step: usize| {
                let (start, end) = (start.clamp(1, total.max(1)), end.clamp(1, total.max(1)));
                let (start, end) = (start.min(end), end.max(start));
                let step = step.clamp(1, (end - start + 1).max(1));
                // Every channel of the source (at this step) stays selected; the range is the page
                // shown, so the wheel and the channel keys scroll past it
                let channels: Vec<usize> = (0..total).step_by(step).collect();
                let first = channels.partition_point(|&c| c < start - 1);
                let n = channels[first..].iter().take_while(|&&c| c < end).count().max(1);
                vm.update(cx, |vm, cx| {
                    vm.set_selection(channels, cx);
                    vm.show_page(n, first, cx);
                })
            })
        };
        let shown = drawn.len();
        let page_len = shown.max(1);
        let summary = format!(
            "Ch {start}–{end} · {shown} of {total}{}",
            match (is_slice, step) {
                (false, _) => " · custom".to_string(),
                (true, 1) => String::new(),
                (true, s) => format!(" · every {s}"),
            }
        );
        let page_prev = {
            let a = apply.clone();
            icon_button("range-prev", IconName::ChevronLeft, "Previous channels")
                .xsmall()
                .disabled(start <= 1)
                .on_click(move |_, _, cx| {
                    let s0 = start.saturating_sub(page_len).max(1);
                    let e0 = (s0 + page_len - 1).min(total.max(1));
                    a(cx, s0, e0, step);
                })
        };
        let page_next = {
            let a = apply.clone();
            icon_button("range-next", IconName::ChevronRight, "Next channels").xsmall().disabled(end >= total).on_click(
                move |_, _, cx| {
                    let e0 = (end + page_len).min(total.max(1));
                    let s0 = e0.saturating_sub(page_len - 1).max(1);
                    a(cx, s0, e0, step);
                },
            )
        };
        let range_head = h_flex()
            .w_full()
            .gap_1()
            .items_center()
            .child(div().flex_1().min_w_0().truncate().text_sm().child(summary))
            .child(page_prev)
            .child(page_next);
        // Quick count chips (M3 tonal/filled pills, zero colored edges)
        let mut count_chips = h_flex().gap_1().flex_wrap();
        for &n in &[4usize, 8, 16, 32] {
            if n < total {
                let a = apply.clone();
                let active = is_slice && step == 1 && shown == n;
                count_chips = count_chips.child(
                    Button::new(SharedString::from(format!("range-n-{n}")))
                        .xsmall()
                        .label(n.to_string())
                        .tooltip(format!("Show {n} channels at once"))
                        .map(|b| if active { b.primary() } else { b.ghost() })
                        .on_click(move |_, _, cx| {
                            let s0 = start.min(total.saturating_sub(n) + 1).max(1);
                            let e0 = (s0 + n - 1).min(total);
                            a(cx, s0, e0, 1);
                        }),
                );
            }
        }
        {
            let a = apply.clone();
            let active = total > 0 && (start, end, step, is_slice) == (1, total, 1, true);
            count_chips = count_chips.child(
                Button::new("range-all")
                    .xsmall()
                    .label("All")
                    .tooltip("Show every channel of the source")
                    .map(|b| if active { b.primary() } else { b.ghost() })
                    .disabled(total == 0)
                    .on_click(move |_, _, cx| a(cx, 1, total, 1)),
            );
        }
        let step_row = {
            let (a1, a2) = (apply.clone(), apply.clone());
            stepper(
                "range-step",
                step.to_string(),
                "Smaller step",
                "Larger step (show every Nth channel)",
                Rc::new(move |cx| a1(cx, start, end, step.saturating_sub(1).max(1))),
                Rc::new(move |cx| a2(cx, start, end, (step + 1).min(total.max(1)))),
            )
        };
        let gain_row = {
            let (a, b) = (vm.clone(), vm.clone());
            stepper(
                "gain",
                v.gain_label(),
                "Lower gain ([ or Alt+wheel on the view)",
                "Higher gain (] or Alt+wheel on the view)",
                Rc::new(move |cx| a.update(cx, |vm, cx| vm.zoom_gain(0.75, cx))),
                Rc::new(move |cx| b.update(cx, |vm, cx| vm.zoom_gain(1.0 / 0.75, cx))),
            )
        };
        let auto = {
            let vm = vm.clone();
            Switch::new("auto-scale")
                .checked(v.auto_scale)
                .label("Fit amplitude to what is shown")
                .on_click(move |on, _, cx| vm.update(cx, |vm, cx| vm.set_auto_scale(*on, cx)))
        };
        let dc = {
            let vm = vm.clone();
            Switch::new("remove-dc")
                .checked(v.remove_dc)
                .label("Remove DC offset")
                .on_click(move |on, _, cx| vm.update(cx, |vm, cx| vm.set_remove_dc(*on, cx)))
        };
        let tick_w_row = {
            let (a, b) = (vm.clone(), vm.clone());
            let cur = v.raster_tick_w;
            stepper(
                "raster-tick-w",
                format!("{cur:.1} px"),
                "Narrower raster ticks",
                "Wider raster ticks",
                Rc::new(move |cx| a.update(cx, |vm, cx| vm.set_raster_tick_w(cur - 0.5, cx))),
                Rc::new(move |cx| b.update(cx, |vm, cx| vm.set_raster_tick_w(cur + 0.5, cx))),
            )
        };
        let tick_h_row = {
            let (a, b) = (vm.clone(), vm.clone());
            let cur = v.raster_tick_h;
            stepper(
                "raster-tick-h",
                format!("{:.0}%", cur * 100.0),
                "Shorter raster ticks",
                "Taller raster ticks",
                Rc::new(move |cx| a.update(cx, |vm, cx| vm.set_raster_tick_h(cur - 0.1, cx))),
                Rc::new(move |cx| b.update(cx, |vm, cx| vm.set_raster_tick_h(cur + 0.1, cx))),
            )
        };

        // Compact 1-line source metadata summary instead of 4 tall rows
        let compact_facts = sources.as_ref().map(|ss| {
            let e = ss.entry(&v.source);
            let line = format!(
                "{} ch · {:.1} kHz · {} · {}",
                e.channels,
                e.sample_rate.rate_hz() / 1e3,
                crate::data::store::duration(e.duration_sec()),
                e.format.name()
            );
            div().text_xs().text_color(muted).truncate().child(line)
        });
        let raw_processed = show_raw_processed_buttons("insp-show", vm.read(cx).store(), cx);
        let mut out = vec![
            Section::new("Source").children(source).children(compact_facts).into_any_element(),
            // View (renamed from Layer) sits directly below Source, with Processed | Raw toggle
            Section::new("View")
                .child(kind)
                .children(raw_processed)
                .when(traces, |d| d.child(row("Colour", color_by)))
                .into_any_element(),
            Section::new("Channels")
                .when(v.kind != TimeViewKind::Raster, |s| {
                    s.child(range_head).child(count_chips).when(total > 8, |s| s.child(row("Step", step_row)))
                })
                .when(v.kind == TimeViewKind::Raster, |s| s.child(row("Shown", div().text_sm().child(v.range_label()))))
                .into_any_element(),
        ];
        if v.kind == TimeViewKind::Raster {
            out.push(
                Section::new("Raster ticks")
                    .child(row("Width", tick_w_row))
                    .child(row("Height", tick_h_row))
                    .into_any_element(),
            );
        }
        if traces {
            out.push(Section::new("Traces").child(row("Gain", gain_row)).into_any_element());
        }
        out.push(Section::new("Scaling").child(auto).child(dc).into_any_element());
        out
    }
}

/// The selection as a slice of the source's `total` channels: (start, end, step) 1-based with the
/// end included, and whether it is one (an even step through ascending channels).
fn slice_of(selection: &[usize], total: usize) -> (usize, usize, usize, bool) {
    match selection {
        [] => (1, total.max(1), 1, false),
        [one] => (one + 1, one + 1, 1, true),
        [first, second, ..] => {
            let last = *selection.last().expect("not empty");
            let step = second.saturating_sub(*first);
            let even = step > 0 && selection.windows(2).all(|w| w[1] == w[0] + step);
            if even { (first + 1, last + 1, step, true) } else { (first + 1, last + 1, 1, false) }
        }
    }
}

/// What a source is: channels, rate, length, how it is stored.
pub fn source_facts(e: &dspk::io::SourceEntry, muted: gpui_kit::Hsla) -> gpui_kit::Div {
    let fact = |k: &'static str, v: String| {
        h_flex()
            .gap_2()
            .child(div().w(px(84.)).text_xs().text_color(muted).child(k))
            .child(div().flex_1().min_w_0().truncate().text_xs().child(v))
    };
    v_flex()
        .gap_0p5()
        .child(fact("Channels", e.channels.to_string()))
        .child(fact("Rate", format!("{} Hz", e.sample_rate.rate_hz())))
        .child(fact("Length", format!("{} ({} samples)", crate::data::store::duration(e.duration_sec()), e.samples)))
        .child(fact("Stored as", format!("{} · {}", e.format.name(), e.unit.symbol())))
}

/// The open recording's default source.
pub(super) fn s_sources_default(
    store: &Entity<Store>,
    cx: &App,
) -> Option<std::sync::Arc<crate::data::recording::Dataset>> {
    Some(store.read(cx).sources()?.default_dataset())
}
