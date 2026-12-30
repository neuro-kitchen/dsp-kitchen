use super::*;

/// Timing of a unit click on real data (the Kilosort4 test recording and its sorting):
/// `cargo test --profile validate -p dspk-app-synapse bench_curation_click -- --ignored --nocapture`.
#[cfg(test)]
mod bench {
    use std::time::Instant;

    use dspk::view::{LocalSignal, SignalBackend};
    use dspk_electrophysiology::curation::views::{ACG_BIN_MS, ACG_HALF_MS};

    use super::*;
    use crate::plots;
    use crate::sorting::Snippets;

    #[test]
    #[ignore = "needs datasets/kilosort4"]
    fn bench_curation_click() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../../../datasets/kilosort4");
        let rec = root.join("ZFM-02370_mini.imec0.ap.short.bin");
        let store = root.join("ZFM-02370_mini.imec0.ap.short.kilosort4.sorting.zarr");
        let t = Instant::now();
        let sorting = SortingData::load(&store).unwrap();
        println!("load sorting: {:.0} ms ({})", t.elapsed().as_secs_f64() * 1e3, sorting.summary());
        let list = dspk_synapse::io::sources(&rec).unwrap();
        let id = dspk::io::default_source(&list).unwrap().id.clone();
        let source: Arc<dyn dspk_ops::base::RecordingSource> =
            Arc::from(dspk_synapse::io::open_source(&rec, &id).unwrap());
        let signal: Arc<dyn SignalBackend> = Arc::new(LocalSignal::open(source, None).unwrap());
        let t = Instant::now();
        let windows = crate::sorting::windows_of(&signal, &sorting);
        println!(
            "windows (once per signal): {:.0} ms, {} × {} samples × {} channels",
            t.elapsed().as_secs_f64() * 1e3,
            windows.starts.len(),
            windows.len,
            windows.channels
        );
        let palette = dspk_app_api::ui::theme::palette::Palette::of(true);
        let style = plots::PlotStyle { palette: &palette, width: PLOT_W, height: PLOT_H, scale: 1.5 };
        let lead = sorting.alive().max_by_key(|&u| sorting.units[u].info.num_spikes).unwrap();
        for _ in 0..3 {
            let t = Instant::now();
            let times = sorting.unit_times(lead);
            let acg = crate::sorting::autocorrelogram(&times, sorting.sample_rate, ACG_HALF_MS, ACG_BIN_MS);
            let _ = plots::to_image(plots::bars(&acg, palette.instance(lead as u64), None, &style));
            let fast = t.elapsed();
            let ch = sorting.units[lead].info.primary_channel;
            let snippets = Snippets::read(&sorting, &windows, &[lead], ch, SPIKES_PER_UNIT);
            let _ = plots::to_image(plots::waveforms(&snippets, &style));
            let pts = snippets.pca2();
            let labels: Vec<Option<u32>> = snippets.rows.iter().map(|(u, _, _)| *u).collect();
            let _ = plots::to_image(plots::scatter(&pts, &labels, &style));
            let sim = crate::curation::similar(&sorting, lead, SIMILAR_MAX);
            let ch = sorting.units[lead].info.primary_channel;
            let tp = sorting.templates.as_ref().unwrap();
            let row = sorting.units[lead].template_row.unwrap();
            let r = tp.row(row);
            let peak = (0..tp.channels)
                .max_by(|&a, &b| {
                    let p = |c: usize| r[c * tp.samples..(c + 1) * tp.samples].iter().fold(0f32, |m, v| m.max(v.abs()));
                    p(a).total_cmp(&p(b))
                })
                .unwrap();
            let nonzero = r.iter().filter(|v| v.abs() > 1e-6).count();
            let neighbours: Vec<(u32, f32)> =
                sim.iter().map(|&(u, sc)| (sorting.units[u].info.primary_channel as u32, sc)).take(5).collect();
            println!(
                "unit id {} primary ch {ch}, template peak ch {peak}, nonzero {nonzero}/{}, top: {neighbours:?}",
                sorting.units[lead].info.unit_id,
                r.len()
            );
            println!(
                "click: fast plots {:.1} ms, all {:.1} ms ({} snippets; best match {:?})",
                fast.as_secs_f64() * 1e3,
                t.elapsed().as_secs_f64() * 1e3,
                snippets.rows.len(),
                sim.first()
            );
        }
    }
}

/// Headless: adding and removing plot views rebuilds the dock without the panels' removal
/// calling back into the workspace mid-update (the panic seen when adding plots), and a rebuild
/// is not taken for the user closing views.
#[cfg(test)]
mod layout_tests {
    use dspk_app_api::data::preferences::Session;
    use gpui_kit::test::TestWindowExt as _;
    use gpui_kit::{Bounds, Point, TestAppContext, WindowBounds, WindowOptions, px, size};

    use super::*;

    #[gpui_kit::test]
    fn adding_and_removing_views_rebuilds_the_dock(cx: &mut TestAppContext) {
        cx.executor().allow_parking();
        let opening = cx.update(|cx| {
            gpui_kit::init(cx);
            dspk_app_api::data::services::Services::install(cx);
            let store = cx.new(|_| Store::new(Session::new(), None));
            let options = WindowOptions {
                window_bounds: Some(WindowBounds::Windowed(Bounds {
                    origin: Point::default(),
                    size: size(px(1400.), px(900.)),
                })),
                ..Default::default()
            };
            gpui_kit::open_window(options, cx, move |window, cx| cx.new(|cx| CurationWorkspace::new(store, window, cx)))
        });
        cx.run_until_parked();
        let (window, ws) = kitchen_ui::window::ready(opening).expect("open test window");
        let before = cx.update(|cx| ws.read(cx).visible.clone());
        for kind in [ViewKind::Acg, ViewKind::Isi, ViewKind::Amplitude] {
            let added = !before.contains(&kind);
            cx.update_window(window, |_, window, cx| ws.update(cx, |w, cx| w.toggle_view(kind, window, cx))).unwrap();
            cx.run_until_parked();
            cx.update_window(window, |_, window, cx| window.render_frame(cx)).unwrap();
            assert_eq!(cx.update(|cx| ws.read(cx).visible.contains(&kind)), added);
        }
        // Every view that was visible and not toggled is still there after three rebuilds
        let after = cx.update(|cx| ws.read(cx).visible.clone());
        for k in before.iter().filter(|k| ![ViewKind::Acg, ViewKind::Isi, ViewKind::Amplitude].contains(k)) {
            assert!(after.contains(k), "{k:?} was not closed by the user: it stays");
        }
    }

    /// The selection stays on its units through edits: the user's, and somebody else's.
    #[gpui_kit::test]
    fn the_selection_follows_the_edits(cx: &mut TestAppContext) {
        use crate::state::tests::{Sorted, opened, until};
        use serde_json::json;

        let sorted = Sorted::new("selection");
        let path = sorted.sorting.clone();
        let (store, st) = opened(cx, &path);
        let opening = cx.update(|cx| {
            gpui_kit::open_window(WindowOptions::default(), cx, move |window, cx| {
                cx.new(|cx| CurationWorkspace::new(store, window, cx))
            })
        });
        cx.run_until_parked();
        let (_, ws) = kitchen_ui::window::ready(opening).expect("open test window");
        let ids = |cx: &mut TestAppContext| {
            cx.run_until_parked();
            cx.update(|cx| ids_of(&ws.read(cx).sorting(cx).unwrap(), &ws.read(cx).selected))
        };
        let edits = |cx: &mut TestAppContext, n: usize| {
            until(cx, &st, |s| s.curation(&path).is_some_and(|now| now.edits == n));
        };
        assert_eq!(ids(cx), [0], "the unit with most spikes");

        cx.update(|cx| {
            ws.update(cx, |w, cx| {
                w.pick_unit(1, true, cx);
                w.merge_selected(cx);
            })
        });
        edits(cx, 1);
        assert_eq!(ids(cx), [3], "the merged unit");

        cx.update(|cx| ws.update(cx, |w, cx| w.unmerge_lead(cx)));
        edits(cx, 2);
        assert_eq!(ids(cx), [0, 1], "the units it was made of");

        // An agent merges the lead with a unit not selected: the selection is in the new unit
        sorted.agent(json!({"op": "merge", "units": [0, 2]}));
        edits(cx, 3);
        let selected = ids(cx);
        assert_eq!(selected.len(), 2);
        assert!(selected[0] > 3 && selected[1] == 1, "{selected:?}");

        // Undone, the merged unit is gone, and the other stays selected
        cx.update(|cx| ws.update(cx, |w, cx| w.undo(false, cx)));
        edits(cx, 2);
        assert_eq!(ids(cx), [1]);
    }
    /// The units selected in a side panel are selected here, and the other way round.
    #[gpui_kit::test]
    fn a_side_panel_and_the_screen_select_the_same_units(cx: &mut TestAppContext) {
        use crate::state::tests::{Sorted, opened, until};
        use dspk_app_api::panels::values;
        use serde_json::json;

        let sorted = Sorted::new("shared");
        let path = sorted.sorting.clone();
        cx.update(super::super::shared::define);
        let (store, st) = opened(cx, &path);
        let opening = cx.update(|cx| {
            gpui_kit::open_window(WindowOptions::default(), cx, move |window, cx| {
                cx.new(|cx| CurationWorkspace::new(store, window, cx))
            })
        });
        cx.run_until_parked();
        let (_, ws) = kitchen_ui::window::ready(opening).expect("open test window");
        let values = cx.update(values);
        let both = |cx: &mut TestAppContext| {
            cx.run_until_parked();
            (cx.update(|cx| ws.read(cx).selected_ids.clone()), values.get("units").unwrap())
        };
        assert_eq!(both(cx), (vec![0], json!([0])), "the screen's first selection");

        values.set("units", json!([2, 1]), "panel:units").unwrap();
        assert_eq!(both(cx), (vec![2, 1], json!([2, 1])));
        cx.update(|cx| ws.update(cx, |w, cx| w.pick_unit(1, false, cx)));
        assert_eq!(both(cx), (vec![1], json!([1])));
        values.set("units", json!([]), "panel:units").unwrap();
        assert_eq!(both(cx), (vec![], json!([])));

        // A panel merges and selects the new unit at once, before the screen has it
        let made = sorted.agent(json!({"op": "merge", "units": [0, 1]}));
        values.set("units", json!([made[0]["unit"]]), "panel:units").unwrap();
        until(cx, &st, |s| s.curation(&path).is_some_and(|now| now.edits == 1));
        assert_eq!(both(cx), (vec![3], json!([3])));
    }
}
