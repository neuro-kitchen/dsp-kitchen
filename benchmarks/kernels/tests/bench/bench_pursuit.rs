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
