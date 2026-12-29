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
}
