//! Compare runs: the shown run against another run of the same view, unit by unit.

use super::*;

impl SortingWorkspace {
    /// Compares the shown run with `other` (loaded first when needed), in the background.
    pub(super) fn compare_with(&mut self, other: PathBuf, cx: &mut Context<Self>) {
        self.compare_with = Some(other.clone());
        self.update_compare(cx);
    }

    pub(super) fn update_compare(&mut self, cx: &mut Context<Self>) {
        let (Some(other), Some(st)) = (self.compare_with.clone(), state(cx)) else { return };
        let Some(shown) = self.store.read(cx).active_view().and_then(sorting_of) else { return };
        if self.matches.as_ref().is_some_and(|(a, b, _)| *a == shown && *b == other) {
            return;
        }
        let (a, b) = (st.read(cx).sorting(&shown), st.read(cx).sorting(&other));
        let (Some(a), Some(b)) = (a, b) else {
            // Loaded first; the comparison follows (SortingLoaded refreshes)
            st.update(cx, |s, cx| {
                s.load(shown.clone(), cx);
                s.load(other.clone(), cx);
            });
            return;
        };
        let work =
            cx.background_spawn(async move { crate::sorting::compare(&a, &b, crate::sorting::MATCH_TOLERANCE_MS) });
        self._compare = Some(cx.spawn(async move |this, cx| {
            let m = work.await;
            let _ = this.update(cx, |w, cx| {
                w.matches = Some((shown, other, m));
                cx.notify();
            });
        }));
    }

    /// The comparison of the shown run with another: each unit's best match and its agreement.
    pub(super) fn compare_view(&self, sorting: &SortingData, cx: &mut Context<Self>) -> AnyElement {
        let t = cx.theme();
        let (muted, border) = (t.muted_foreground, t.border);
        let view = self.store.read(cx).active_view().cloned();
        let shown = view.as_ref().and_then(sorting_of);
        let runs: Vec<PathBuf> =
            view.as_ref().map(runs_of).unwrap_or_default().into_iter().filter(|r| Some(r) != shown.as_ref()).collect();
        let names: Vec<SharedString> = runs
            .iter()
            .map(|p| SharedString::from(file_label(p).trim_end_matches(".sorting.zarr").to_string()))
            .collect();
        let current = self.compare_with.as_ref().and_then(|c| runs.iter().position(|r| r == c));
        let me = cx.entity().downgrade();
        let runs2 = runs.clone();
        let pick = MenuSelect::new("compare-with", names, current, move |i, _, cx| {
            let _ = me.update(cx, |w, cx| w.compare_with(runs2[i].clone(), cx));
        });
        let other = self.compare_with.as_ref().and_then(|p| state(cx).and_then(|s| s.read(cx).sorting(p)));
        let palette = self.store.read(cx).palette();
        let summary = |s: &SortingData| {
            let mut labels: BTreeMap<String, usize> = BTreeMap::new();
            for u in s.alive() {
                *labels.entry(s.units[u].info.quality_label.clone()).or_default() += 1;
            }
            let l = labels.iter().map(|(k, v)| format!("{v} {k}")).collect::<Vec<_>>().join(" · ");
            format!("{} · {} units · {} spikes · {l}", s.sorter, s.alive().count(), s.times.len())
        };
        let rows = self
            .matches
            .as_ref()
            .filter(|(a, b, _)| Some(a) == shown.as_ref() && Some(b) == self.compare_with.as_ref())
            .map(|(_, _, m)| m.clone())
            .unwrap_or_default();
        let agreeing = rows.iter().filter(|r| r.2 >= 0.8).count();
        v_flex()
            .id("sorting-compare")
            .flex_1()
            .min_h_0()
            .overflow_y_scroll()
            .p_3()
            .gap_3()
            .child(
                h_flex()
                    .gap_2()
                    .child(div().text_sm().font_weight(FontWeight::SEMIBOLD).child("Compare with"))
                    .child(pick),
            )
            .when(runs.is_empty(), |d| {
                d.child(div().text_xs().text_color(muted).child(
                    "Run another sorter (or the same with other settings): every run of this view can be compared.",
                ))
            })
            .child(div().text_xs().child(format!("Shown: {}", summary(sorting))))
            .children(other.as_ref().map(|o| div().text_xs().child(format!("Other: {}", summary(o)))))
            .when(!rows.is_empty(), |d| {
                d.child(div().text_xs().text_color(muted).child(format!(
                    "{agreeing} of {} units found in both (agreement ≥ 0.8; spikes within {} ms count as the same)",
                    rows.len(),
                    crate::sorting::MATCH_TOLERANCE_MS
                )))
            })
            .child(v_flex().children(rows.iter().take(200).map(|&(u, v, sc)| {
                let other_id = other.as_ref().map_or_else(
                    || "?".to_string(),
                    |o| o.units.get(v).map_or("?".into(), |x| x.info.unit_id.to_string()),
                );
                h_flex()
                    .h(px(22.))
                    .gap_3()
                    .border_b_1()
                    .border_color(border)
                    .child(div().size(px(8.)).rounded_full().bg(color(palette.instance(u as u64))))
                    .child(div().w(px(80.)).text_xs().child(format!("Unit {}", sorting.units[u].info.unit_id)))
                    .child(div().w(px(80.)).text_xs().child(format!("↔ unit {other_id}")))
                    .child(div().w(px(50.)).text_xs().font_weight(FontWeight::SEMIBOLD).child(format!("{sc:.2}")))
                    .child(div().h(px(4.)).w(px(120. * sc)).rounded_sm().bg(color(palette.instance(u as u64))))
                    .child(
                        div().text_xs().text_color(muted).child(format!("{} spikes", sorting.units[u].info.num_spikes)),
                    )
            })))
            .into_any_element()
    }
}
