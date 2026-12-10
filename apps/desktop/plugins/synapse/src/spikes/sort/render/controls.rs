//! The Sort mode's side panels: the sorter and what it reads, the part of the recording, the
//! probe, what Run will do and the run's progress (left, [`super::cards`]); the sorter's
//! parameters (right, [`super::super::params`]).

use super::chips::{about_line, chip, icon_chip, tone_chip};
use super::*;

impl SortingWorkspace {
    /// The sorter's side (left: sorter, part, probe, Run) and the right panel (parameters, runs).
    pub(in crate::spikes::sort) fn control_grid(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> (AnyElement, AnyElement) {
        self.sync_inputs(window, cx);
        self.apply_reuse(window, cx);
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
                })
                // What is installed, where, and each program's sorters
                .child(
                    Button::new("sorters-programs")
                        .ghost()
                        .icon(gpui_kit::assets::IconName::Package)
                        .label("Programs…")
                        .tooltip("What is installed, where, and what each program sorts with")
                        .on_click(|_, window, cx| {
                            window.dispatch_action(Box::new(kitchen_shell::RunCommand { id: "shell.programs".into() }), cx)
                        }),
                ),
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
                let programs = format!(
                    "Sorter programs {}: {}",
                    d.version,
                    d.programs.iter().map(|p| dspk_session::paths::short_path(p)).collect::<Vec<_>>().join(", ")
                );
                let raw = d.sorters.get(self.sorter).is_some_and(|s| s.raw_input);
                let info = d.sorters.get(self.sorter);
                let license = info.map(|s| s.license.clone()).unwrap_or_default();
                let program = info.filter(|s| !s.program.is_empty()).map(|s| (s.program.clone(), d.version.clone()));
                let citation = info.map(|s| s.citation.clone()).unwrap_or_default();
                // One chip for what it reads: green when the sorter takes the raw recording
                let input_text = match (raw, steps) {
                    (true, 0) => "✓ reads raw".to_string(),
                    (true, n) => format!("✓ reads raw · {n} view step{} skipped", if n == 1 { "" } else { "s" }),
                    (false, _) => "reads the processed view".to_string(),
                };
                let chips = h_flex()
                    .flex_wrap()
                    .gap_1()
                    .child(tone_chip("sorter-chip-input", input_text, input, raw.then_some(cx.theme().success), cx))
                    .when_some(program, |d, (p, version)| {
                        d.child(icon_chip(
                            "sorter-chip-program",
                            gpui_kit::assets::IconName::Package,
                            format!("{p} {version}"),
                            programs.clone(),
                            cx,
                        ))
                    })
                    .when(!license.is_empty(), |d| d.child(chip("sorter-chip-license", license.clone(), format!("Licence of the sorter: {license}"), cx)))
                    .when(!recipes.is_empty(), |d| {
                        d.child(chip(
                            "sorter-chip-recipes",
                            format!("{} sorter recipe{}", recipes.len(), if recipes.len() == 1 { "" } else { "s" }),
                            format!(
                                "Recipes labelled sorter: {}. They chain ops only: detection and clustering are not Pipeline nodes yet, so they cannot run here yet.",
                                recipes.join(", ")
                            ),
                            cx,
                        ))
                    });
                let about = about_line(about, citation, cx);
                Section::new("Sorter")
                    .child(pick)
                    .child(about)
                    .child(chips)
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
            .child(self.range.clone())
            .child(div().text_xs().text_color(muted).child("Sort a minute first to try settings."))
            .child(row("Probe", probe_pick));
        let run = match running {
            Some((_, fraction, line)) => self.run_card(fraction, line, cx),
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
        let left = v_flex()
            .id("sorting-controls")
            .size_full()
            .overflow_y_scroll()
            .p_3()
            .gap_4()
            .child(sorter_section)
            .child(part)
            .child(self.settings_card(cx))
            .child(run)
            .into_any_element();
        let right = self.right_panel(cx);
        (left, right)
    }

    /// The right panel: Parameters | Runs.
    fn right_panel(&mut self, cx: &mut Context<Self>) -> AnyElement {
        let border = cx.theme().border;
        let me = cx.entity().downgrade();
        let runs = crate::spikes::runs::runs(&self.store, cx).len();
        let tab = |id: &'static str, label: String, which: RightTab| {
            let me = me.clone();
            Button::new(id).ghost().small().label(label).selected(self.right_tab == which).on_click(move |_, _, cx| {
                let _ = me.update(cx, |w, cx| {
                    w.right_tab = which;
                    cx.notify();
                });
            })
        };
        let bar = h_flex()
            .h(px(36.))
            .flex_none()
            .px_2()
            .gap_1()
            .border_b_1()
            .border_color(border)
            .child(tab("sorting-right-params", "Parameters".into(), RightTab::Parameters))
            .child(tab(
                "sorting-right-runs",
                if runs > 0 { format!("Runs · {runs}") } else { "Runs".into() },
                RightTab::Runs,
            ));
        let body = match self.right_tab {
            RightTab::Parameters => self.params_panel(cx),
            RightTab::Runs => {
                let me_order = me.clone();
                let me = me.clone();
                let reuse: crate::spikes::runs::Reuse = std::rc::Rc::new(move |path, _, cx| {
                    let _ = me.update(cx, |w, cx| w.reuse(path, cx));
                });
                let controls = crate::spikes::runs::ListControls {
                    query: self.runs_query.clone(),
                    order: self.runs_order,
                    set_order: std::rc::Rc::new(move |o, _, cx| {
                        let _ = me_order.update(cx, |w, cx| {
                            w.runs_order = o;
                            cx.notify();
                        });
                    }),
                };
                crate::spikes::runs::list(&self.store, Some(reuse), Some(&controls), cx).into_any_element()
            }
        };
        v_flex().size_full().child(bar).child(div().flex_1().min_h_0().child(body)).into_any_element()
    }
}
