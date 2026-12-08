use super::*;

impl SortingWorkspace {
    // ------------------------------------------------------------------------
    // Columns
    // ------------------------------------------------------------------------

    /// The sorter's side (left: sorter, part, probe, Run, runs) and its parameters (right).
    pub(super) fn control_grid(&mut self, window: &mut Window, cx: &mut Context<Self>) -> (AnyElement, AnyElement) {
        self.sync_inputs(window, cx);
        let t = cx.theme();
        let (muted, danger) = (t.muted_foreground, t.danger);
        let running = self.store.read(cx).job.as_ref().map(|j| (j.label.clone(), j.fraction, j.line.clone()));
        let me = cx.entity().downgrade();
        let sorter_section = match &self.described {
            None => Section::new("Sorter").child(div().text_xs().text_color(muted).child("Asking the sorter programs what they run…")),
            Some(Err(e)) => Section::new("Sorter")
                .child(div().text_xs().text_color(danger).child(e.clone()))
                // The desktop installs the program itself (a page sorts on its server)
                .when(dspk_app_api::platform::LOCAL_FILES, |d| {
                    let me = me.clone();
                    d.child(
                        Button::new("sorters-install")
                            .primary()
                            .icon(gpui_kit::component::IconName::ArrowDown)
                            .label(if self.installing { "Installing sorters…" } else { "Install sorters" })
                            .tooltip("Download the sorter programs for this computer from this version's release (each checked against its manifest)")
                            .disabled(self.installing)
                            .on_click(move |_, _, cx| {
                                let _ = me.update(cx, |w, cx| w.install_sorters(cx));
                            }),
                    )
                })
                .child({
                    let me = me.clone();
                    Button::new("sorters-retry").outline().label("Look again").on_click(move |_, _, cx| {
                        let _ = me.update(cx, |w, cx| w.describe(cx));
                    })
                }),
            Some(Ok(d)) => {
                let names: Vec<SharedString> = d.sorters.iter().map(|s| SharedString::from(s.name.clone())).collect();
                let pick = {
                    let me = me.clone();
                    MenuSelect::new("sorting-sorter", names, Some(self.sorter), move |i, _, cx| {
                        let _ = me.update(cx, |w, cx| {
                            w.sorter = i;
                            cx.notify();
                        });
                    })
                };
                let about = d.sorters.get(self.sorter).map(|s| s.about.clone()).unwrap_or_default();
                let steps = self.store.read(cx).active_view().map_or(0, |v| v.ops.iter().filter(|o| o.enabled).count());
                let input = match d.sorters.get(self.sorter) {
                    Some(s) if s.raw_input && steps > 0 => format!(
                        "Reads the raw recording: {} filters, re-references and whitens it itself, so the view's {steps} processing step{} {} not applied.",
                        s.name,
                        if steps == 1 { "" } else { "s" },
                        if steps == 1 { "is" } else { "are" }
                    ),
                    Some(s) if s.raw_input => format!("Reads the raw recording ({} preprocesses it itself).", s.name),
                    Some(_) => "Reads the view's processed recording.".to_string(),
                    None => String::new(),
                };
                let recipes: Vec<String> = self.store.read(cx).doc.recipes.values().filter(|r| r.is_sorter()).map(|r| r.name.clone()).collect();
                Section::new("Sorter")
                    .child(pick)
                    .child(div().text_xs().text_color(muted).child(about))
                    .child(div().text_xs().text_color(muted).child(input))
                    .when(!recipes.is_empty(), |d| {
                        d.child(div().text_xs().text_color(muted).child(format!(
                            "Recipes labelled sorter: {}. They chain ops only: detection and clustering are not Pipeline nodes yet, so they cannot run here yet.",
                            recipes.join(", ")
                        )))
                    })
                    .child(div().text_xs().text_color(muted).truncate().child(format!(
                        "sorter programs {} · {}",
                        d.version,
                        d.programs.iter().map(|p| dspk_session::paths::short_path(p)).collect::<Vec<_>>().join(", ")
                    )))
            }
        };
        let probe = state(cx).map_or(0, |s| s.read(cx).probe);
        let probe_pick = MenuSelect::new(
            "sorting-probe",
            PROBES.iter().map(|(_, n)| SharedString::from(*n)).collect(),
            Some(probe),
            move |i, _, cx| {
                if let Some(st) = state(cx) {
                    st.update(cx, |s, cx| {
                        s.probe = i;
                        s.choices_changed(cx);
                    });
                }
            },
        );
        let part = Section::new("Part of the recording")
            .child(row("Start (s)", div().w_full().child(Input::new(&self.start).small())))
            .child(row("Duration (s)", div().w_full().child(Input::new(&self.duration).small())))
            .child({
                let me = me.clone();
                Button::new("sorting-visible-window").ghost().xsmall().label("Use the visible window").on_click(
                    move |_, window, cx| {
                        let _ = me.update(cx, |w, cx| w.use_visible_window(window, cx));
                    },
                )
            })
            .child(
                div()
                    .text_xs()
                    .text_color(muted)
                    .child("Sort a minute first to try settings; an empty duration sorts to the end."),
            )
            .child(row("Probe", probe_pick));
        // Each parameter: its name over a full-width input (its default as the placeholder), its
        // help under it; nothing wider than the panel
        let params = v_flex().gap_3().children(self.inputs.iter().map(|(p, input)| {
            v_flex()
                .gap_1()
                .child(div().text_sm().font_weight(FontWeight::SEMIBOLD).truncate().child(p.name.replace('_', " ")))
                .child(div().w_full().child(Input::new(input).small()))
                .when(!p.help.is_empty(), |d| {
                    d.child(div().text_xs().text_color(muted).line_clamp(3).child(p.help.clone()))
                })
        }));
        let run = match running {
            Some((label, fraction, line)) => v_flex()
                .gap_1()
                .child(div().text_xs().child(format!(
                    "{label}{}",
                    fraction.map(|f| format!(" · {:.0} %", f * 100.0)).unwrap_or_default()
                )))
                .child(div().text_xs().text_color(muted).truncate().child(line))
                .child({
                    let store = self.store.clone();
                    Button::new("sorting-cancel")
                        .outline()
                        .small()
                        .label("Cancel")
                        .on_click(move |_, _, cx| store.update(cx, |s, cx| s.cancel_job(cx)))
                })
                .into_any_element(),
            None => {
                let me = me.clone();
                let me_ask = me.clone();
                let ready = matches!(self.described, Some(Ok(_))) && self.store.read(cx).active_view().is_some();
                // Why the last run did not start, or how the last job failed
                let failed = self
                    .run_error
                    .clone()
                    .or_else(|| self.store.read(cx).last_failed.as_ref().map(|(label, e)| format!("{label}: {e}")));
                v_flex()
                    .gap_1()
                    .child(Button::new("sorting-run").primary().icon(Icon::new(IconName::Play)).label("Run").disabled(!ready).on_click(move |_, _, cx| {
                        let _ = me.update(cx, |w, cx| w.run(cx));
                    }))
                    .children(failed.filter(|_| self.rerun_ask.is_none()).map(|e| div().id("sorting-run-error").text_xs().text_color(danger).line_clamp(4).child(e)))
                    .children(self.rerun_ask.clone().map(|(earlier, when)| {
                        let (me2, me3) = (me_ask.clone(), me_ask.clone());
                        let sorter = self.described.as_ref().and_then(|d| d.as_ref().ok()).and_then(|d| d.sorters.get(self.sorter)).map(|s| s.name.clone()).unwrap_or_default();
                        let text = format!(
                            "{sorter} already sorted this part of the recording{}. Run it again? The new run is kept beside it.",
                            when.map(|w| format!(" ({w})")).unwrap_or_default()
                        );
                        v_flex()
                            .id("sorting-rerun-ask")
                            .gap_1()
                            .child(div().text_xs().child(text))
                            .child(
                                h_flex()
                                    .gap_1()
                                    .child(Button::new("sorting-rerun").small().outline().label("Run again").on_click(move |_, _, cx| {
                                        let _ = me2.update(cx, |w, cx| {
                                            w.rerun = true;
                                            w.run(cx);
                                        });
                                    }))
                                    .child(Button::new("sorting-open-earlier").small().ghost().label("Open that run").on_click(move |_, _, cx| {
                                        let p = earlier.clone();
                                        let _ = me3.update(cx, |w, cx| {
                                            w.rerun_ask = None;
                                            w.show_run(p, cx);
                                        });
                                    })),
                            )
                    }))
                    .into_any_element()
            }
        };
        let n = self.inputs.len();
        let left = v_flex()
            .id("sorting-controls")
            .size_full()
            .overflow_y_scroll()
            .p_3()
            .gap_4()
            .child(sorter_section)
            .child(part)
            .child(run)
            .child(self.runs(cx))
            .into_any_element();
        let right = v_flex()
            .id("sorting-parameters")
            .size_full()
            .overflow_y_scroll()
            .p_3()
            .gap_3()
            .child(
                div().text_xs().font_weight(FontWeight::SEMIBOLD).text_color(muted).child(format!("PARAMETERS · {n}")),
            )
            .child(
                div()
                    .text_xs()
                    .text_color(muted)
                    .child("Empty: the default (shown in grey). Typed values go to the sorter."),
            )
            .child(params)
            .into_any_element();
        (left, right)
    }

    pub(super) fn runs(&self, cx: &mut Context<Self>) -> impl IntoElement + use<> {
        let t = cx.theme();
        let (muted, border, accent) = (t.muted_foreground, t.border, t.accent);
        let view = self.store.read(cx).active_view().cloned();
        let runs = view.as_ref().map(runs_of).unwrap_or_default();
        let linked = view.as_ref().and_then(sorting_of);
        let me = cx.entity().downgrade();
        let rows: Vec<_> = runs
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let on = linked.as_ref() == Some(p);
                let name = file_label(p).trim_end_matches(".sorting.zarr").to_string();
                let (me, p) = (me.clone(), p.clone());
                h_flex()
                    .id(("sorting-run", i))
                    .h(px(26.))
                    .px_2()
                    .gap_1p5()
                    .rounded_md()
                    .cursor_pointer()
                    .when(on, |d| d.bg(accent))
                    .child(Icon::new(gpui_kit::assets::IconName::Activity).xsmall().text_color(muted))
                    .child(div().flex_1().min_w_0().truncate().text_xs().child(name))
                    .on_click(move |_, _, cx| {
                        let _ = me.update(cx, |w, cx| w.show_run(p.clone(), cx));
                    })
            })
            .collect();
        let store = self.store.clone();
        let _ = border;
        v_flex()
            .id("sorting-runs")
            .flex_none()
            .gap_0p5()
            .child(
                h_flex()
                    .h(px(24.))
                    .child(div().flex_1().text_xs().font_weight(FontWeight::SEMIBOLD).text_color(muted).child("RUNS"))
                    .child(
                        Button::new("sorting-to-curation")
                            .ghost()
                            .xsmall()
                            .icon(Icon::new(gpui_kit::assets::IconName::Microscope))
                            .label("Curate")
                            .tooltip("Judge and edit the shown run's units")
                            .disabled(linked.is_none())
                            .on_click(move |_, _, cx| {
                                store.update(cx, |s, cx| s.set_workspace(Workspace::Curation, cx))
                            }),
                    ),
            )
            .when(rows.is_empty(), |d| {
                d.child(div().px_1().text_xs().text_color(muted).child("None yet: Run above. Each run is kept here."))
            })
            .children(rows)
    }

    pub(super) fn units(&self, sorting: &SortingData, cx: &mut Context<Self>) -> impl IntoElement + use<> {
        let t = cx.theme();
        let (muted, border, bg) = (t.muted_foreground, t.border, t.background);
        let palette = self.store.read(cx).palette();
        let channel = self.channel;
        let n_units = channel.map_or(0, |c| Self::channel_units(sorting, c).len());
        let cards = self.cards.iter().map(|(u, image)| {
            let info = &sorting.units[*u].info;
            v_flex()
                .w(px(CARD_W))
                .flex_none()
                .rounded_md()
                .border_1()
                .border_color(border)
                .bg(bg)
                .overflow_hidden()
                .child(
                    h_flex()
                        .h(px(24.))
                        .px_2()
                        .gap_1p5()
                        .child(div().size(px(8.)).rounded_full().bg(color(palette.instance(*u as u64))))
                        .child(
                            div().text_xs().font_weight(FontWeight::SEMIBOLD).child(format!("Unit {}", info.unit_id)),
                        )
                        .child(div().flex_1())
                        .child(div().text_xs().text_color(muted).child(info.quality_label.clone())),
                )
                .child(img(image.clone()).w(px(CARD_W)).h(px(CARD_IMG_H)))
                .child(h_flex().h(px(22.)).px_2().text_xs().text_color(muted).child(format!(
                    "spikes {} · {:.2} Hz · SNR {}",
                    info.num_spikes,
                    info.firing_rate_hz,
                    if info.snr.is_finite() { format!("{:.1}", info.snr) } else { "—".into() }
                )))
        });
        let title = match channel {
            Some(c) => format!(
                "Channel {c} · {n_units} unit{}{}",
                if n_units == 1 { "" } else { "s" },
                if n_units > MAX_CARDS { format!(" (largest {MAX_CARDS} shown)") } else { String::new() }
            ),
            None => "Pick a channel on the right".to_string(),
        };
        v_flex()
            .id("sorting-units")
            .flex_1()
            .min_w_0()
            .h_full()
            .overflow_y_scroll()
            .p_3()
            .gap_3()
            .child(
                h_flex()
                    .gap_2()
                    .child(div().text_sm().font_weight(FontWeight::SEMIBOLD).child(title))
                    .when(self.computing, |d| d.child(div().text_xs().text_color(muted).child("Reading spikes…"))),
            )
            .child(h_flex().flex_wrap().gap_2().children(cards))
            .child(
                v_flex()
                    .gap_1()
                    .child(
                        div()
                            .text_xs()
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(muted)
                            .child("CLUSTERS · PC1 × PC2 of the channel's spikes (unsorted grey)"),
                    )
                    .child(match &self.clusters {
                        Some(i) => img(i.clone()).w(px(480.)).h(px(360.)).rounded_md().into_any_element(),
                        None => div().h(px(120.)).text_xs().text_color(muted).child("—").into_any_element(),
                    }),
            )
    }
}

impl Render for SortingWorkspace {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let (bg, border, muted) = (cx.theme().background, cx.theme().border, cx.theme().muted_foreground);
        let (controls, parameters) = self.control_grid(window, cx);
        let (left_w, right_w, left_open, right_open) = {
            let s = self.store.read(cx);
            (
                s.panel_width("sorting.left", LEFT_W),
                s.panel_width("sorting.right", RIGHT_W),
                s.panel_open("sorting.left"),
                s.panel_open("sorting.right"),
            )
        };
        let sorting = self.sorting(cx);
        let me = cx.entity().downgrade();
        let tab = |id: &'static str, label: &'static str, which: CenterTab| {
            let me = me.clone();
            Button::new(id).ghost().small().label(label).selected(self.tab == which).on_click(move |_, _, cx| {
                let _ = me.update(cx, |w, cx| w.set_tab(which, cx));
            })
        };
        let tabs = h_flex()
            .h(px(36.))
            .flex_none()
            .px_2()
            .gap_1()
            .border_b_1()
            .border_color(border)
            .child(tab("sorting-tab-channel", "Channels", CenterTab::Channel))
            .child(tab("sorting-tab-templates", "Templates", CenterTab::Templates))
            .child(tab("sorting-tab-compare", "Compare runs", CenterTab::Compare));
        let centre: AnyElement = match (&sorting, self.tab) {
            (Some(s), CenterTab::Channel) => h_flex()
                .flex_1()
                .min_h_0()
                .child(
                    div()
                        .w(px(CHANNELS_W))
                        .flex_none()
                        .h_full()
                        .border_r_1()
                        .border_color(border)
                        .child(self.table.clone()),
                )
                .child(self.units(s, cx))
                .into_any_element(),
            (Some(_), CenterTab::Templates) => {
                div().flex_1().min_h_0().p_2().child(self.grid.clone()).into_any_element()
            }
            (Some(s), CenterTab::Compare) => self.compare_view(s, cx),
            (None, _) => div()
                .flex_1()
                .child(EmptyState::new(
                    gpui_kit::assets::IconName::SlidersHorizontal,
                    "No sorting shown yet",
                    "Choose a sorter and a part of the recording on the left, its parameters on the right, then Run.",
                ))
                .into_any_element(),
        };
        let _ = muted;
        let left_rail = rail(vec![toggle_item(
            &self.store,
            "sorting.left",
            Icon::new(gpui_kit::assets::IconName::SlidersHorizontal),
            "Sorter, part of the recording, runs",
            cx,
        )]);
        let right_rail = rail(vec![toggle_item(
            &self.store,
            "sorting.right",
            Icon::new(gpui_kit::assets::IconName::Settings2),
            "The sorter's parameters",
            cx,
        )]);
        // The rails, panels, the centre and the strip are cards on the chrome, PANE_GAP apart
        // (kitchen-ui); a side panel starts after the padding, its rail and a gap
        let side_offset = PANE_GAP + RAIL_W + PANE_GAP;
        let card = || div().rounded(px(RADIUS_LG)).overflow_hidden().bg(bg);
        v_flex()
            .id("sorting-workspace")
            .size_full()
            .p(px(PANE_GAP))
            .gap(px(PANE_GAP))
            .bg(dspk_app_api::ui::theme::color::chrome())
            .on_drag_move(cx.listener(|this, e: &DragMoveEvent<PanelResize>, _, cx| {
                follow_panel_drag(&this.store, e, cx);
                cx.notify();
                this.strip.update(cx, |_, cx| cx.notify());
            }))
            .child(
                h_flex()
                    .flex_1()
                    .min_h_0()
                    .gap(px(PANE_GAP))
                    .child(left_rail)
                    .when(left_open, |d| {
                        d.child(card().relative().w(px(left_w)).flex_none().h_full().child(controls).child(panel_edge(
                            "sorting.left",
                            Side::Left,
                            side_offset,
                        )))
                    })
                    .child(card().flex().flex_col().flex_1().min_w_0().h_full().child(tabs).child(centre))
                    .when(right_open, |d| {
                        d.child(
                            card().relative().w(px(right_w)).flex_none().h_full().child(parameters).child(panel_edge(
                                "sorting.right",
                                Side::Right,
                                side_offset,
                            )),
                        )
                    })
                    .child(right_rail),
            )
            .child(self.strip.clone())
    }
}
