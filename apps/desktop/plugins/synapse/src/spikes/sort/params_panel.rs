//! The right panel's Parameters: the chosen sorter's parameters by stage (as the program says,
//! in its order), each switch with the values it turns on beneath it (folded while it is off);
//! a search, Changed only, and Reset.

use super::*;
use dspk_electrophysiology::sorting::describe::ParamKind;

/// A stage's entries: a parameter, and the ones it turns on (indices into the inputs).
type Entry = (usize, Vec<usize>);

impl SortingWorkspace {
    /// The parameters by stage: (stage, entries), in the program's order.
    fn by_stage(&self, stages: &[String]) -> Vec<(String, Vec<Entry>)> {
        let index = |name: &str| self.inputs.iter().position(|p| p.param.name == name);
        let mut led = std::collections::HashSet::new();
        for p in &self.inputs {
            led.extend(p.param.enables.iter().filter_map(|n| index(n)));
        }
        let mut out: Vec<(String, Vec<Entry>)> = stages.iter().map(|s| (s.clone(), Vec::new())).collect();
        for (i, p) in self.inputs.iter().enumerate().filter(|(i, _)| !led.contains(i)) {
            let stage = if p.param.stage.is_empty() { "Parameters".to_string() } else { p.param.stage.clone() };
            let kids = p.param.enables.iter().filter_map(|n| index(n)).collect();
            match out.iter_mut().find(|(s, _)| *s == stage) {
                Some((_, e)) => e.push((i, kids)),
                None => out.push((stage, vec![(i, kids)])),
            }
        }
        out.retain(|(_, e)| !e.is_empty());
        out
    }

    /// Whether parameter `i` is listed under the search and Changed only.
    fn listed(&self, i: usize, query: &str, cx: &App) -> bool {
        let p = &self.inputs[i];
        (!self.changed_only || p.value(cx).is_some())
            && (query.is_empty()
                || p.param.name.to_lowercase().contains(query)
                || p.param.help.to_lowercase().contains(query))
    }

    /// Whether switch `i` is on (its value, else its default).
    fn on(&self, i: usize, cx: &App) -> bool {
        let p = &self.inputs[i];
        p.value(cx).unwrap_or_else(|| p.param.default.clone()) == "true"
    }

    /// The panel.
    pub(in crate::spikes::sort) fn params_panel(&mut self, cx: &mut Context<Self>) -> AnyElement {
        let t = cx.theme();
        let (muted, border) = (t.muted_foreground, t.border);
        let me = cx.entity().downgrade();
        let stages = self
            .described
            .as_ref()
            .and_then(|d| d.as_ref().ok())
            .and_then(|d| d.sorters.get(self.sorter))
            .map(|s| s.stages.clone())
            .unwrap_or_default();
        let changed = self.inputs.iter().filter(|p| p.value(cx).is_some()).count();
        let query = self.param_search.read(cx).value().trim().to_lowercase();
        let searching = !query.is_empty() || self.changed_only;
        let me_reset = me.clone();
        let me_only = me.clone();
        let head = v_flex()
            .gap_2()
            .child(
                h_flex()
                    .gap_2()
                    .items_center()
                    .child(
                        div()
                            .flex_1()
                            .text_sm()
                            .font_weight(FontWeight::SEMIBOLD)
                            .child(format!("{} parameters", self.inputs.len())),
                    )
                    .when(changed > 0, |d| {
                        d.child(
                            Button::new("params-reset-all")
                                .ghost()
                                .xsmall()
                                .label(format!("Reset {changed}"))
                                .on_click(move |_, window, cx| {
                                    let _ = me_reset.update(cx, |w, cx| {
                                        for p in &mut w.inputs {
                                            p.reset(window, cx);
                                        }
                                        cx.notify();
                                    });
                                }),
                        )
                    }),
            )
            .child(
                h_flex()
                    .gap_2()
                    .items_center()
                    .child(div().flex_1().child(Input::new(&self.param_search).small().cleanable(true)))
                    .child(
                        Button::new("params-changed-only")
                            .ghost()
                            .xsmall()
                            .label(format!("Changed · {changed}"))
                            .selected(self.changed_only)
                            .tooltip("List only the parameters changed from their defaults")
                            .on_click(move |_, _, cx| {
                                let _ = me_only.update(cx, |w, cx| {
                                    w.changed_only = !w.changed_only;
                                    cx.notify();
                                });
                            }),
                    ),
            );
        let head = head.child(self.presets_row(changed, cx));
        let mut col = v_flex().id("sorting-parameters").size_full().overflow_y_scroll().p_3().gap_4().child(head);
        for (stage, entries) in self.by_stage(&stages) {
            let mut rows: Vec<AnyElement> = Vec::new();
            for (lead, kids) in entries {
                let kids_listed: Vec<usize> = kids.iter().copied().filter(|&k| self.listed(k, &query, cx)).collect();
                // Searching: a switch shows when it or one of its values matches; its values open
                let lead_listed = self.listed(lead, &query, cx);
                if !lead_listed && kids_listed.is_empty() {
                    continue;
                }
                let lead_row = self.param_row(lead, &self.inputs[lead], cx);
                let is_switch = self.inputs[lead].param.kind == ParamKind::Switch;
                if kids.is_empty() || !is_switch {
                    rows.push(lead_row);
                    continue;
                }
                let open = searching || self.on(lead, cx);
                let shown: Vec<usize> = if searching { kids_listed } else { kids.clone() };
                let mut group = v_flex().gap_1().p_2().rounded_md().border_1().border_color(border).child(lead_row);
                if open {
                    group = group.child(
                        v_flex()
                            .gap_1()
                            .pl_3()
                            .border_l_2()
                            .border_color(border)
                            .children(shown.iter().map(|&k| self.param_row(k, &self.inputs[k], cx))),
                    );
                } else {
                    group = group.child(div().text_xs().text_color(muted).child(format!(
                        "Off: {} value{} folded",
                        kids.len(),
                        if kids.len() == 1 { "" } else { "s" }
                    )));
                }
                rows.push(group.into_any_element());
            }
            if rows.is_empty() {
                continue;
            }
            col = col.child(
                v_flex()
                    .gap_1()
                    .child(
                        div().text_xs().font_weight(FontWeight::SEMIBOLD).text_color(muted).child(stage.to_uppercase()),
                    )
                    .children(rows),
            );
        }
        col.into_any_element()
    }
}
