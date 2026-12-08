//! The Sort mode's side panels: the sorter and what it reads, the part of the recording, the
//! probe, Run / Cancel and its progress (left); the sorter's parameters (right).

use super::*;

impl SortingWorkspace {
    /// The sorter's side (left: sorter, part, probe, Run, runs) and its parameters (right).
    pub(in crate::spikes::sort) fn control_grid(&mut self, window: &mut Window, cx: &mut Context<Self>) -> (AnyElement, AnyElement) {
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
            .child(crate::spikes::runs::list(&self.store, cx))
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
}
