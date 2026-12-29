//! Compare runs: the shown run against another run of the same view, unit by unit.

use super::*;
use crate::spikes::run_name::RunNameShown as _;

/// How the records of runs `a` and `b` differ (`None`: not read yet, or one has no record).
pub(super) struct Differences {
    a: PathBuf,
    b: PathBuf,
    rows: Option<Vec<(String, String, String)>>,
}

impl SortingWorkspace {
    /// Compares the shown run with `other` (loaded first when needed), in the background.
    pub(super) fn compare_with(&mut self, other: PathBuf, cx: &mut Context<Self>) {
        self.compare_with = Some(other.clone());
        self.update_compare(cx);
        self.update_differences(false, cx);
    }

    /// Reads how A's and B's records differ, off the UI thread: when the pair changed, or `again`.
    pub(super) fn update_differences(&mut self, again: bool, cx: &mut Context<Self>) {
        let pair = crate::spikes::runs::shown(cx).zip(self.compare_with.clone()).filter(|(a, b)| a != b);
        let Some((a, b)) = pair else {
            self.differences = None;
            return;
        };
        let same = self.differences.as_ref().is_some_and(|d| d.a == a && d.b == b);
        if same && !again {
            return;
        }
        if !same {
            self.differences = Some(Differences { a: a.clone(), b: b.clone(), rows: None });
        }
        let read = cx.background_spawn({
            let (a, b) = (a.clone(), b.clone());
            async move { dspk_electrophysiology::sorting::record::differences(&a, &b) }
        });
        cx.spawn(async move |this, cx| {
            let rows = read.await;
            let _ = this.update(cx, |w, cx| {
                if let Some(d) = w.differences.as_mut().filter(|d| d.a == a && d.b == b) {
                    d.rows = rows;
                    cx.notify();
                }
            });
        })
        .detach();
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

    /// B from anywhere: a sorting picked from a folder (another computer's run, a copy), with
    /// its folder named when it is not one of this recording's runs.
    fn elsewhere_row(&self, runs: &[crate::spikes::runs::Run], cx: &mut Context<Self>) -> Option<AnyElement> {
        if !dspk_app_api::platform::LOCAL_FILES || dspk_app_api::platform::remote::served() {
            return None;
        }
        let outside = self.compare_with.as_ref().filter(|p| !runs.iter().any(|r| &r.path == *p));
        let muted = cx.theme().muted_foreground;
        let me = cx.entity().downgrade();
        Some(
            h_flex()
                .gap_2()
                .items_center()
                .when_some(outside, |d, p| {
                    d.child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .truncate()
                            .text_xs()
                            .text_color(muted)
                            .child(format!("B: {}", p.display())),
                    )
                })
                .when(outside.is_none(), |d| d.child(div().flex_1()))
                .child(
                    Button::new("compare-elsewhere")
                        .ghost()
                        .xsmall()
                        .label("Compare with a sorting elsewhere…")
                        .tooltip("Pick a .sorting.zarr made anywhere (another computer, a copy) as B")
                        .on_click(move |_, _, cx| {
                            let rx = cx.prompt_for_paths(gpui_kit::PathPromptOptions {
                                files: false,
                                directories: true,
                                multiple: false,
                                prompt: Some("Compare with a sorting (.sorting.zarr)".into()),
                            });
                            let me = me.clone();
                            cx.spawn(async move |cx| {
                                let Ok(Ok(Some(paths))) = rx.await else { return };
                                let Some(path) = paths.into_iter().next() else { return };
                                let _ = me.update(cx, |w, cx| w.compare_with(path, cx));
                            })
                            .detach();
                        }),
                )
                .into_any_element(),
        )
    }

    /// How A's and B's settings differ (from their records), as a small table.
    fn settings_differences(&self, a: Option<&PathBuf>, cx: &App) -> Option<AnyElement> {
        let shown = self.differences.as_ref().filter(|d| Some(&d.a) == a && Some(&d.b) == self.compare_with.as_ref());
        let diffs = shown?.rows.as_ref()?;
        let t = cx.theme();
        let (muted, border) = (t.muted_foreground, t.border);
        let cell = |s: String, w: f32| div().w(px(w)).flex_none().truncate().text_xs().child(s);
        Some(
            v_flex()
                .gap_0p5()
                .p_2()
                .rounded_md()
                .border_1()
                .border_color(border)
                .child(div().text_xs().font_weight(FontWeight::SEMIBOLD).text_color(muted).child(if diffs.is_empty() {
                    "SETTINGS · the same in A and B".to_string()
                } else {
                    format!("SETTINGS · {} different", diffs.len())
                }))
                .children(diffs.iter().map(|(what, x, y)| {
                    h_flex()
                        .gap_3()
                        .child(
                            div()
                                .w(px(200.))
                                .flex_none()
                                .truncate()
                                .text_xs()
                                .text_color(muted)
                                .child(what.replace('_', " ")),
                        )
                        .child(cell(format!("A  {x}"), 140.))
                        .child(cell(format!("B  {y}"), 140.))
                }))
                .into_any_element(),
        )
    }

    /// The comparison of two runs: A (the run shown; picking another shows it) against B, each
    /// named by sorter, part and when it ran; each A unit's best match in B and their agreement.
    pub(super) fn compare_view(&self, sorting: &SortingData, cx: &mut Context<Self>) -> AnyElement {
        let t = cx.theme();
        let (muted, border, secondary) = (t.muted_foreground, t.border, t.secondary);
        let shown = crate::spikes::runs::shown(cx);
        let runs = crate::spikes::runs::runs(&self.store, cx);
        let names: Vec<SharedString> = runs.iter().map(|r| SharedString::from(r.label.long())).collect();
        let label_of =
            |p: &Option<PathBuf>| p.as_ref().and_then(|p| runs.iter().find(|r| &r.path == p)).map(|r| r.label.clone());
        let a_at = shown.as_ref().and_then(|p| runs.iter().position(|r| &r.path == p));
        let b_at = self.compare_with.as_ref().and_then(|p| runs.iter().position(|r| &r.path == p));
        let (paths_a, paths_b) = (
            runs.iter().map(|r| r.path.clone()).collect::<Vec<_>>(),
            runs.iter().map(|r| r.path.clone()).collect::<Vec<_>>(),
        );
        let store = self.store.clone();
        let pick_a = MenuSelect::new("compare-a", names.clone(), a_at, move |i, _, cx| {
            crate::spikes::runs::show(&store, paths_a[i].clone(), cx);
        });
        let me = cx.entity().downgrade();
        let pick_b = MenuSelect::new("compare-b", names, b_at, move |i, _, cx| {
            let _ = me.update(cx, |w, cx| w.compare_with(paths_b[i].clone(), cx));
        })
        .placeholder("Choose a run to compare with…");
        let other = self.compare_with.as_ref().and_then(|p| state(cx).and_then(|s| s.read(cx).sorting(p)));
        let palette = self.store.read(cx).palette();
        let summary = |s: &SortingData| {
            let mut labels: BTreeMap<String, usize> = BTreeMap::new();
            for u in s.alive() {
                *labels.entry(s.units[u].info.quality_label.clone()).or_default() += 1;
            }
            let l = labels.iter().map(|(k, v)| format!("{v} {k}")).collect::<Vec<_>>().join(" · ");
            format!(
                "{} units · {} spikes{}",
                s.alive().count(),
                s.times.len(),
                if l.is_empty() { String::new() } else { format!(" · {l}") }
            )
        };
        let side = |letter: &'static str, pick: MenuSelect, about: Option<String>, when: Option<String>| {
            v_flex()
                .flex_1()
                .min_w_0()
                .gap_1()
                .p_2()
                .rounded_md()
                .border_1()
                .border_color(border)
                .child(
                    h_flex()
                        .gap_2()
                        .items_center()
                        .child(
                            div()
                                .flex_none()
                                .px_1p5()
                                .rounded_sm()
                                .bg(secondary)
                                .text_xs()
                                .font_weight(FontWeight::BOLD)
                                .child(letter),
                        )
                        .child(div().flex_1().min_w_0().child(pick)),
                )
                .children(when.map(|w| div().text_xs().text_color(muted).child(format!("Ran {w}"))))
                .children(about.map(|a| div().text_xs().child(a)))
        };
        let la = label_of(&shown);
        let lb = label_of(&self.compare_with);
        let rows = self
            .matches
            .as_ref()
            .filter(|(a, b, _)| Some(a) == shown.as_ref() && Some(b) == self.compare_with.as_ref())
            .map(|(_, _, m)| m.clone())
            .unwrap_or_default();
        let agreeing = rows.iter().filter(|r| r.2 >= 0.8).count();
        let same = shown.is_some() && shown == self.compare_with;
        let head = |t: &'static str, w: f32| {
            div().w(px(w)).flex_none().text_xs().font_weight(FontWeight::SEMIBOLD).text_color(muted).child(t)
        };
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
                    .items_start()
                    .child(side("A", pick_a, Some(summary(sorting)), la.as_ref().and_then(|l| l.when())))
                    .child(div().pt_2().text_sm().text_color(muted).child("vs"))
                    .child(side("B", pick_b, other.as_ref().map(|o| summary(o)), lb.as_ref().and_then(|l| l.when()))),
            )
            .children(self.elsewhere_row(&runs, cx))
            .children(self.settings_differences(shown.as_ref(), cx))
            .when(runs.len() < 2, |d| {
                d.child(div().text_xs().text_color(muted).child(
                    "Run another sorter (or the same with other settings): every run of this recording can be compared.",
                ))
            })
            .when(same, |d| d.child(div().text_xs().text_color(muted).child("A and B are the same run: choose another B.")))
            .when(!rows.is_empty() && !same, |d| {
                d.child(div().text_sm().child(format!(
                    "{agreeing} of {} A units have a match in B (agreement ≥ 0.8; spikes within {} ms count as the same)",
                    rows.len(),
                    crate::sorting::MATCH_TOLERANCE_MS
                )))
                .child(
                    h_flex()
                        .h(px(22.))
                        .gap_3()
                        .border_b_1()
                        .border_color(border)
                        .child(div().w(px(8.)).flex_none())
                        .child(head("A unit", 80.))
                        .child(head("B unit", 80.))
                        .child(head("Agreement", 170.))
                        .child(head("A spikes", 80.)),
                )
            })
            .child(v_flex().children(rows.iter().filter(|_| !same).take(200).map(|&(u, v, sc)| {
                let other_id = other.as_ref().map_or_else(
                    || "?".to_string(),
                    |o| o.units.get(v).map_or("?".into(), |x| x.info.unit_id.to_string()),
                );
                h_flex()
                    .h(px(22.))
                    .gap_3()
                    .border_b_1()
                    .border_color(border)
                    .child(div().flex_none().size(px(8.)).rounded_full().bg(color(palette.instance(u as u64))))
                    .child(div().w(px(80.)).flex_none().text_xs().child(format!("Unit {}", sorting.units[u].info.unit_id)))
                    .child(div().w(px(80.)).flex_none().text_xs().child(format!("unit {other_id}")))
                    .child(
                        h_flex()
                            .w(px(170.))
                            .flex_none()
                            .gap_2()
                            .child(div().w(px(32.)).text_xs().font_weight(FontWeight::SEMIBOLD).child(format!("{sc:.2}")))
                            .child(div().h(px(4.)).w(px(120. * sc)).rounded_sm().bg(color(palette.instance(u as u64)))),
                    )
                    .child(div().w(px(80.)).flex_none().text_xs().text_color(muted).child(sorting.units[u].info.num_spikes.to_string()))
            })))
            .into_any_element()
    }
}
