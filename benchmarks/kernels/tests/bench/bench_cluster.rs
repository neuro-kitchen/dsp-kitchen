//! Clustering distances (`.tasks/next/57_dspk-ops-kernels.md`, item 3): k-means' assignment
//! element by element against the norm identity `‖x‖² + ‖c‖² − 2 x·c` with a matmul.
//!
//! ```text
//! cargo test -p dspk-benchmarks --profile validate --test bench -- --ignored --nocapture bench_cluster::
//! ```

use std::time::Instant;

use dspk_benchmarks::Report;
use dspk_ops::base::ComputeTarget;
use dspk_ops::cluster::{Assign, DevicePoints, execute_assign_with};
use dspk_ops::core::buffer;

const ITERATIONS: usize = 7;
const N: usize = 200_000;

fn v(i: usize) -> f32 {
    ((i.wrapping_mul(2_654_435_761) >> 9) % 10_000) as f32 / 1_000.0 - 5.0
}

/// Standard normal values (a fixed seed).
pub fn gaussian() -> impl FnMut() -> f32 {
    let mut state = 0x1357_9BDFu64;
    let mut uniform = move || {
        // splitmix64: every value of a row independent of the others
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let z = (state ^ (state >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        (((z ^ (z >> 31)) >> 40) as f32 + 0.5) / (1u64 << 24) as f32
    };
    move || (-2.0 * uniform().ln()).sqrt() * (std::f32::consts::TAU * uniform()).cos()
}

/// `n × d` points around `clusters` random centres, `spread` apart (in units of their noise).
fn blobs(n: usize, d: usize, clusters: usize, spread: f32) -> Vec<f32> {
    let mut g = gaussian();
    let centers: Vec<f32> = (0..clusters * d).map(|_| spread * g()).collect();
    (0..n * d).map(|e| centers[(e / d) % clusters * d + e % d] + g()).collect()
}

/// k-means against e-means on real-looking points (Gaussian blobs, close and far apart) and on
/// noise without clusters: inertia decides, the time is beside it.
#[test]
#[ignore = "benchmark: run with --ignored --nocapture"]
fn emeans_quality() {
    use dspk_ops::cluster::{EMeansInit, EMeansOptions, KMeansOptions, execute_emeans, execute_kmeans};
    for target in ComputeTarget::for_tests() {
        let Ok(client) = target.client() else { continue };
        println!("\n{} — e-means quality, {N} points", target.name());
        let mut record = Report::new(
            "kernels/emeans-quality",
            target.name(),
            &format!("k-means and e-means on {N} points of Gaussian blobs: inertia and the time of one fit"),
        );
        for d in [16usize, 64] {
            for k in [16usize, 128] {
                for (data, spread) in [("far", 4.0f32), ("close", 0.7), ("noise", 0.0)] {
                    let points = DevicePoints::upload(&client, &blobs(N, d, k, spread), N, d);
                    let mut fit = |name: &str, f: &dyn Fn() -> f64| {
                        f();
                        let s = Instant::now();
                        let inertia = f();
                        let ms = s.elapsed().as_secs_f64() * 1e3;
                        let label = format!("d {d:2} k {k:4} {data:5} {name}");
                        println!("  {label:30} {ms:9.1} ms  inertia {inertia:.5e}");
                        record.case(&label, &[N, d, k], ms, &[("inertia", inertia)]);
                    };
                    fit("k-means", &|| execute_kmeans(&client, &points, k, &KMeansOptions::default()).inertia as f64);
                    let plus = EMeansOptions { init: EMeansInit::PlusPlus, ..Default::default() };
                    fit("e-means++", &|| execute_emeans(&client, &points, k, &plus).kmeans.inertia as f64);
                    fit("e-means", &|| {
                        execute_emeans(
                            &client,
                            &points,
                            k,
                            &EMeansOptions { init: EMeansInit::Random, ..Default::default() },
                        )
                        .kmeans
                        .inertia as f64
                    });
                }
            }
        }
        record.write().expect("writing the record");
    }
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
                for how in [Assign::Original, Assign::NormIdentity] {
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
/// `Assign::Original`) against the norm identity (`Assign::NormIdentity`).
#[test]
#[ignore = "benchmark: run with --ignored --nocapture"]
fn emeans_assignment() {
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
                "e-means of {N} float32 points: original assignment against the norm identity; median of {ITERATIONS} runs"
            ),
        );
        for d in [32usize, 48, 64] {
            let x: Vec<f32> = (0..N * d).map(v).collect();
            let points = DevicePoints::upload(&client, &x, N, d);
            for k in [16usize, 128, 1024] {
                for assign in [Assign::Original, Assign::NormIdentity] {
                    let run = || {
                        execute_emeans(&client, &points, k, &EMeansOptions { assign, ..Default::default() })
                            .kmeans
                            .inertia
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
                    let label = format!("d {d:2} k {k:4} {assign}");
                    println!("  {label:32} {ms:8.2} ms");
                    record.case(&label, &[N, d, k], ms, &[]);
                }
            }
        }
        record.write().expect("writing the record");
    }
}

/// The GMM's E-step (full covariances): element by element (`GmmEStep::Original`) against the
/// whitened form `‖xᵀL_c − μ_cᵀL_c‖²` with one batched matmul (`GmmEStep::Whitened`). Ten EM
/// iterations.
#[test]
#[ignore = "benchmark: run with --ignored --nocapture"]
fn gmm_e_step() {
    use dspk_ops::cluster::{GmmClusterer, GmmCovarianceKind, GmmEStep};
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
                "10 EM iterations of a full-covariance GMM on {SPIKES} float32 spikes: original E-step against the whitened one; median of {ITERATIONS} fits"
            ),
        );
        for d in [8usize, 16, 32, 64] {
            let x: Vec<f32> = (0..SPIKES * d).map(v).collect();
            for k in [4usize, 16, 32] {
                let mut gmm = GmmClusterer::new(k, k, GmmCovarianceKind::Full);
                gmm.max_iterations = 10;
                gmm.tolerance = 0.0;
                for e_step in [GmmEStep::Original, GmmEStep::Whitened] {
                    let gmm = gmm.clone().with_e_step(e_step);
                    let run = || gmm.fit_k(&client, &x, SPIKES, d, k, None).num_clusters;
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
                    let label = format!("d {d:2} k {k:2} {e_step}");
                    println!("  {label:32} {ms:8.2} ms");
                    record.case(&label, &[SPIKES, d, k], ms, &[]);
                }
            }
        }
        record.write().expect("writing the record");
    }
}

/// Whole fits on the same points: k-means (default options) against e-means (default options),
/// both with the tuned choices as shipped. Times and inertias side by side.
#[test]
#[ignore = "benchmark: run with --ignored --nocapture"]
fn kmeans_against_emeans() {
    use dspk_ops::cluster::{EMeansOptions, KMeansOptions, execute_emeans, execute_kmeans};
    for target in ComputeTarget::for_tests() {
        let Ok(client) = target.client() else {
            continue;
        };
        println!("\n{} — whole fits, {N} points", target.name());
        let mut record = Report::new(
            "kernels/kmeans-vs-emeans",
            target.name(),
            &format!("whole k-means and e-means fits of {N} float32 points, default options; median of 3 runs"),
        );
        for d in [16usize, 64] {
            let x: Vec<f32> = (0..N * d).map(v).collect();
            let points = DevicePoints::upload(&client, &x, N, d);
            for k in [16usize, 128, 1024] {
                for name in ["k-means", "e-means"] {
                    let run = || match name {
                        "k-means" => execute_kmeans(&client, &points, k, &KMeansOptions::default()).inertia,
                        _ => execute_emeans(&client, &points, k, &EMeansOptions::default()).kmeans.inertia,
                    };
                    let inertia = run();
                    let mut t: Vec<f64> = (0..3)
                        .map(|_| {
                            let s = Instant::now();
                            run();
                            s.elapsed().as_secs_f64() * 1e3
                        })
                        .collect();
                    t.sort_by(f64::total_cmp);
                    let label = format!("d {d:2} k {k:4} {name}");
                    println!("  {label:24} {:9.1} ms  inertia {inertia:.4e}", t[1]);
                    record.case(&label, &[N, d, k], t[1], &[]);
                }
            }
        }
        record.write().expect("writing the record");
    }
}
