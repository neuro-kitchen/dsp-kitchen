//! Timings and accuracy of the symmetric eigensolver at whitening sizes, on the discrete and the
//! integrated GPU (wgpu): one 384 × 384 channel covariance (the global path) and 384 local 32 × 32
//! neighbourhoods (the batched shared-memory path). Ignored by default:
//!
//! ```text
//! cargo test -p dspk-benchmarks --release --test bench -- --ignored --nocapture bench_eigen::
//! ```

use std::time::Instant;

use dspk_benchmarks::Report;

use cubecl::device::{WgpuDevice, WgpuDeviceKind};
use cubecl::prelude::*;
use dspk_ops::core::buffer;
use dspk_ops::linalg::{EigenOptions, SymmetricEigen, symmetric_eigen_batched};

/// Channels of a Neuropixels probe, and a local whitening neighbourhood.
const CHANNELS: usize = 384;
const NEIGHBOURHOOD: usize = 32;

/// A covariance-like SPD matrix with eigenvalues spread over `decades` orders of magnitude
/// (`Q diag(λ) Qᵀ`, `Q` from Householder reflections), row-major `[n, n]`.
fn spd(n: usize, decades: f64, seed: usize) -> Vec<f64> {
    let lambda: Vec<f64> = (0..n).map(|i| 10f64.powf(-decades * i as f64 / (n - 1).max(1) as f64)).collect();
    let mut a: Vec<f64> = (0..n * n).map(|e| if e / n == e % n { lambda[e / n] } else { 0.0 }).collect();
    for r in 0..3 {
        let v: Vec<f64> = (0..n).map(|i| (((i + 31 * r + seed) * 7919) % 211) as f64 / 211.0 - 0.5).collect();
        let vv: f64 = v.iter().map(|x| x * x).sum();
        // A ← H A H with H = I − 2 v vᵀ / vᵀv
        let h = |i: usize, j: usize| (if i == j { 1.0 } else { 0.0 }) - 2.0 * v[i] * v[j] / vv;
        let ha: Vec<f64> = (0..n * n).map(|e| (0..n).map(|k| h(e / n, k) * a[k * n + e % n]).sum()).collect();
        a = (0..n * n).map(|e| (0..n).map(|k| ha[(e / n) * n + k] * h(k, e % n)).sum()).collect();
    }
    a
}

/// Largest `‖A v − λ v‖ / λ` over the eigenpairs (relative residual, so small eigenvalues count).
fn worst_relative_residual(a: &[f64], e: &SymmetricEigen) -> f64 {
    let n = e.n;
    (0..n)
        .map(|k| {
            let r: f64 = (0..n)
                .map(|i| {
                    let av: f64 = (0..n).map(|j| a[i * n + j] * e.vectors[j * n + k]).sum();
                    (av - e.values[k] * e.vectors[i * n + k]).powi(2)
                })
                .sum::<f64>()
                .sqrt();
            r / e.values[k].abs().max(f64::MIN_POSITIVE)
        })
        .fold(0.0, f64::max)
}

fn bench(device: &str, client: &Client, report: &mut Report) {
    for (n, batch) in [(CHANNELS, 1usize), (NEIGHBOURHOOD, CHANNELS)] {
        let mats: Vec<f64> = (0..batch).flat_map(|b| spd(n, 3.0, b)).collect();
        let handle = buffer::upload(client, &mats.iter().map(|&x| x as f32).collect::<Vec<_>>());
        // Warm-up (compilation), then one timed solve: the readback inside waits for the device
        symmetric_eigen_batched::<f32>(client, &handle, batch, n, EigenOptions::default());
        let start = Instant::now();
        let eig = symmetric_eigen_batched::<f32>(client, &handle, batch, n, EigenOptions::default());
        let ms = start.elapsed().as_secs_f64() * 1e3;
        let worst = worst_relative_residual(&mats[..n * n], &eig[0]);
        println!("{device:>6} | {batch:>3} x {n:>3}x{n:<3} | {ms:>9.2} ms | worst relative residual {worst:.2e}");
        report.case(
            &format!("{batch} × {n}x{n} symmetric eigen"),
            &[batch, n, n],
            ms,
            &[("worst_relative_residual", worst)],
        );
    }
}

#[test]
#[ignore = "benchmark: run with --ignored --nocapture"]
fn bench_eigensolver() {
    for (name, kind) in [("dGPU", WgpuDeviceKind::DiscreteGpu(0)), ("iGPU", WgpuDeviceKind::IntegratedGpu(0))] {
        let mut report = Report::new(
            "kernels/eigen",
            &format!("wgpu {name}"),
            "one timed solve after a warm-up (the readback waits for the device); SPD matrices with eigenvalues over 3 decades",
        );
        bench(name, &dspk_ops::base::compute::open_device(cubecl::Device::Wgpu(WgpuDevice::new(kind))), &mut report);
        report.write().expect("writing the record");
    }
}
