//! Matching pursuit's scoring (every start × every atom, each pass): one unit per start looping
//! over the atom rows, against one batched matmul per block of starts (each channel's windows as a
//! strided view by the atom rows on it) (`.tasks/next/57_dspk-ops-kernels.md`, item 2). Whole
//! calls, uploads and pick downloads included, as the sorters make them.
//!
//! ```text
//! cargo test -p dspk-benchmarks --profile validate --test bench -- --ignored --nocapture bench_pursuit::
//! ```

use std::time::Instant;

use cubecl::prelude::*;
use dspk_benchmarks::Report;
use dspk_ops::base::ComputeTarget;
use dspk_ops::linalg::{Atom, MatchingPursuitOptions, MpScore, matching_pursuit_with};

const ITERATIONS: usize = 5;
const CHANNELS: usize = 384;
/// 1 s at 30 kHz.
const SAMPLES: usize = 30_000;
const LEN: usize = 61;
const PER_UNIT: usize = 16;

fn noise(i: usize) -> f32 {
    ((i.wrapping_mul(2_654_435_761) >> 7) % 10_000) as f32 / 10_000.0 - 0.5
}

fn bench(client: &Client, record: &mut Report) {
    let data: Vec<f32> = (0..CHANNELS * SAMPLES).map(|i| noise(i) * 4.0).collect();
    for units in [16usize, 64, 192] {
        let chans: Vec<Vec<usize>> =
            (0..units).map(|u| (0..PER_UNIT).map(|j| (u * 5 + j) % CHANNELS).collect()).collect();
        let rows: Vec<Vec<f32>> =
            (0..units).map(|u| (0..PER_UNIT * LEN).map(|e| noise(u * 7919 + e) * 10.0).collect()).collect();
        let atoms: Vec<Atom<'_>> = (0..units).map(|u| Atom { channels: &chans[u], rows: &rows[u] }).collect();
        let options =
            MatchingPursuitOptions { min_scale: 0.5, max_scale: 2.0, min_explained_energy: 1e9, max_passes: 1 };
        for score in [MpScore::PerStart, MpScore::Matmul] {
            let run = || matching_pursuit_with(client, &data, CHANNELS, SAMPLES, &atoms, LEN, &options, score);
            run();
            let mut times: Vec<f64> = (0..ITERATIONS)
                .map(|_| {
                    let t = Instant::now();
                    run();
                    t.elapsed().as_secs_f64() * 1e3
                })
                .collect();
            times.sort_by(f64::total_cmp);
            let ms = times[ITERATIONS / 2];
            let label = format!("units {units:3} {score:?}");
            println!("  {label:32} {ms:8.2} ms");
            record.case(&label, &[CHANNELS, SAMPLES, units], ms, &[]);
        }
    }
}

#[test]
#[ignore = "benchmark: run with --ignored --nocapture"]
fn pursuit_scoring() {
    for target in ComputeTarget::for_tests() {
        match target.client() {
            Ok(client) => {
                println!("\n{} — {CHANNELS} × {SAMPLES} float32, atoms {PER_UNIT} × {LEN}", target.name());
                let mut record = Report::new(
                    "kernels/pursuit",
                    target.name(),
                    &format!(
                        "one matching-pursuit pass (scoring all starts × atoms) on {CHANNELS} × {SAMPLES} float32, atoms on {PER_UNIT} channels × {LEN} samples; median of {ITERATIONS} whole calls"
                    ),
                );
                bench(&client, &mut record);
                record.write().expect("writing the record");
            }
            Err(e) => println!("{}: skipped ({e})", target.name()),
        }
    }
}

/// Local SVD features (`LocalSvd::transform`): one unit per (peak, component, neighbour) against
/// the windows gathered and one batched matmul (`.tasks/next/57_dspk-ops-kernels.md`, item 2).
#[test]
#[ignore = "benchmark: run with --ignored --nocapture"]
fn local_svd_projection() {
    use dspk_ops::core::buffer;
    use dspk_ops::linalg::{ChannelNeighbourhoods, LocalProject, LocalSvd};
    let (n_before, width, comps, peaks) = (20usize, 60usize, 5usize, 20_000usize);
    // Rows with their peak at n_before, for a fit with `comps` components
    let rows: Vec<f32> =
        (0..200 * width).map(|e| if e % width == n_before { 10.0 + noise(e) } else { noise(e * 31) * 4.0 }).collect();
    let svd = LocalSvd::fit_rows(&rows, width, n_before, comps);
    // Four columns at 20 µm, 50 µm radius: about 20 neighbours
    let pos: Vec<[f32; 2]> = (0..CHANNELS).map(|c| [(c % 4) as f32 * 20.0, (c / 4) as f32 * 20.0]).collect();
    let nb = ChannelNeighbourhoods::within_radius(&pos, 50.0);
    let peak_samples: Vec<u32> = (0..peaks).map(|p| (100 + p * 1_487 % (SAMPLES - 200)) as u32).collect();
    let peak_channels: Vec<u32> = (0..peaks).map(|p| (p * 7 % CHANNELS) as u32).collect();
    let data: Vec<f32> = (0..CHANNELS * SAMPLES).map(|i| noise(i) * 4.0).collect();
    for target in ComputeTarget::for_tests() {
        let Ok(client) = target.client() else {
            continue;
        };
        println!("\n{} — {peaks} peaks, {comps} components × {width}, {} neighbours", target.name(), nb.max_neighbours);
        let mut record = Report::new(
            "kernels/local-svd-projection",
            target.name(),
            &format!(
                "local SVD features of {peaks} peaks on {CHANNELS} × {SAMPLES} float32, {comps} components × {width} samples, {} neighbours; median of {ITERATIONS} calls",
                nb.max_neighbours
            ),
        );
        let handle = buffer::upload(&client, &data);
        for how in [LocalProject::Direct, LocalProject::Matmul] {
            let run = || {
                let f =
                    svd.transform_with(&client, &handle, CHANNELS, SAMPLES, &peak_samples, &peak_channels, &nb, how);
                buffer::download::<f32>(&client, f).len()
            };
            run();
            let mut times: Vec<f64> = (0..ITERATIONS)
                .map(|_| {
                    let t = Instant::now();
                    run();
                    t.elapsed().as_secs_f64() * 1e3
                })
                .collect();
            times.sort_by(f64::total_cmp);
            let ms = times[ITERATIONS / 2];
            println!("  {:32} {ms:8.2} ms", format!("{how:?}"));
            record.case(&format!("{how:?}"), &[peaks, comps, width], ms, &[]);
        }
        record.write().expect("writing the record");
    }
}
