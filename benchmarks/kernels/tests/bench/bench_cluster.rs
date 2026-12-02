//! Clustering distances (`.tasks/next/57_dspk-ops-kernels.md`, item 3): k-means' assignment
//! element by element against the norm identity `‖x‖² + ‖c‖² − 2 x·c` with a matmul.
//!
//! ```text
//! cargo test -p dspk-benchmarks --profile validate --test bench -- --ignored --nocapture bench_cluster::
//! ```

use std::time::Instant;

use dspk_benchmarks::Report;
use dspk_ops::base::ComputeTarget;
use dspk_ops::cluster::{AssignKernel, DevicePoints, execute_assign_with};
use dspk_ops::core::buffer;

const ITERATIONS: usize = 7;
const N: usize = 200_000;

fn v(i: usize) -> f32 {
    ((i.wrapping_mul(2_654_435_761) >> 9) % 10_000) as f32 / 1_000.0 - 5.0
}

#[test]
#[ignore = "benchmark: run with --ignored --nocapture"]
fn kmeans_assignment() {
    for target in ComputeTarget::for_tests() {
        let Ok(client) = target.client() else {
            continue;
        };
        println!("\n{} — {N} points", target.name());
        let mut record = Report::new(
            "kernels/kmeans-assign",
            target.name(),
            &format!(
                "k-means assignment of {N} float32 points: direct against the norm identity; median of {ITERATIONS} calls"
            ),
        );
        for d in [16usize, 24, 32, 48, 64] {
            let x: Vec<f32> = (0..N * d).map(v).collect();
            let points = DevicePoints::upload(&client, &x, N, d);
            for k in [16usize, 128, 1024] {
                let centers: Vec<f32> = (0..k * d).map(|i| v(i * 7 + 3)).collect();
                for how in [AssignKernel::Direct, AssignKernel::NormIdentity] {
                    let run = || {
                        let (l, _) = execute_assign_with(&client, &points, &centers, k, how);
                        buffer::download::<u32>(&client, l).len()
                    };
                    run();
                    let mut t: Vec<f64> = (0..ITERATIONS)
                        .map(|_| {
                            let s = Instant::now();
                            run();
                            s.elapsed().as_secs_f64() * 1e3
                        })
                        .collect();
                    t.sort_by(f64::total_cmp);
                    let ms = t[ITERATIONS / 2];
                    let label = format!("d {d:2} k {k:4} {how:?}");
                    println!("  {label:32} {ms:8.2} ms");
                    record.case(&label, &[N, d, k], ms, &[]);
                }
            }
        }
        record.write().expect("writing the record");
    }
}

/// e-means (mini-batches, then a full assignment): the element-by-element search (tuned choices
/// pinned) against the norm identity (unpinned; taken where `prefers_norm_identity`).
#[test]
#[ignore = "benchmark: run with --ignored --nocapture"]
fn emeans_assignment() {
    use dspk_ops::base::compute::pin_tuned_choices;
    use dspk_ops::cluster::{EMeansOptions, execute_emeans};
    for target in ComputeTarget::for_tests() {
        let Ok(client) = target.client() else {
            continue;
        };
        println!("\n{} — e-means, {N} points", target.name());
        let mut record = Report::new(
            "kernels/emeans-assign",
            target.name(),
            &format!(
                "e-means of {N} float32 points: pinned (element by element) against unpinned (norm identity where chosen); median of {ITERATIONS} runs"
            ),
        );
        for d in [32usize, 48, 64] {
            let x: Vec<f32> = (0..N * d).map(v).collect();
            let points = DevicePoints::upload(&client, &x, N, d);
            for k in [16usize, 128, 1024] {
                for pinned in [true, false] {
                    let run = || {
                        let _pin = pinned.then(pin_tuned_choices);
                        execute_emeans(&client, &points, k, &EMeansOptions::default()).kmeans.inertia
                    };
                    run();
                    let mut t: Vec<f64> = (0..ITERATIONS)
                        .map(|_| {
                            let s = Instant::now();
                            run();
                            s.elapsed().as_secs_f64() * 1e3
                        })
                        .collect();
                    t.sort_by(f64::total_cmp);
                    let ms = t[ITERATIONS / 2];
                    let label = format!("d {d:2} k {k:4} {}", if pinned { "Direct" } else { "NormIdentity" });
                    println!("  {label:32} {ms:8.2} ms");
                    record.case(&label, &[N, d, k], ms, &[]);
                }
            }
        }
        record.write().expect("writing the record");
    }
}

/// The GMM's E-step (full covariances): element by element (tuned choices pinned) against the
/// whitened form `‖xᵀL_c − μ_cᵀL_c‖²` with one batched matmul (unpinned). Ten EM iterations.
#[test]
#[ignore = "benchmark: run with --ignored --nocapture"]
fn gmm_e_step() {
    use dspk_ops::base::compute::pin_tuned_choices;
    use dspk_ops::cluster::{GmmClusterer, GmmCovarianceKind};
    const SPIKES: usize = 50_000;
    for target in ComputeTarget::for_tests() {
        let Ok(client) = target.client() else {
            continue;
        };
        println!("\n{} — GMM, {SPIKES} spikes, 10 iterations", target.name());
        let mut record = Report::new(
            "kernels/gmm-e-step",
            target.name(),
            &format!(
                "10 EM iterations of a full-covariance GMM on {SPIKES} float32 spikes: pinned (element by element) against unpinned (whitened, matmul); median of {ITERATIONS} fits"
            ),
        );
        for d in [8usize, 16, 32] {
            let x: Vec<f32> = (0..SPIKES * d).map(v).collect();
            for k in [4usize, 16, 32] {
                let mut gmm = GmmClusterer::new(k, k, GmmCovarianceKind::Full);
                gmm.max_iterations = 10;
                gmm.tolerance = 0.0;
                for pinned in [true, false] {
                    let run = || {
                        let _pin = pinned.then(pin_tuned_choices);
                        gmm.fit_k(&client, &x, SPIKES, d, k, None).num_clusters
                    };
                    run();
                    let mut t: Vec<f64> = (0..ITERATIONS)
                        .map(|_| {
                            let s = Instant::now();
                            run();
                            s.elapsed().as_secs_f64() * 1e3
                        })
                        .collect();
                    t.sort_by(f64::total_cmp);
                    let ms = t[ITERATIONS / 2];
                    let label = format!("d {d:2} k {k:2} {}", if pinned { "Direct" } else { "Whitened" });
                    println!("  {label:32} {ms:8.2} ms");
                    record.case(&label, &[SPIKES, d, k], ms, &[]);
                }
            }
        }
        record.write().expect("writing the record");
    }
}
