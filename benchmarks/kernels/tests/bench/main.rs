//! Kernel benchmarks (`--ignored`), one test binary: each file a module.
//!
//! Run one module: `cargo test --test bench -- <module>::`.

mod bench_cluster;
mod bench_correlate;
mod bench_detect;
mod bench_eigen;
mod bench_hdbscan;
mod bench_kernels;
mod bench_linalg;
mod bench_pursuit;
mod bench_reduce;
mod bench_upload;
mod bench_vector;

/// Values without structure in `-5..5.13`, the same every run.
fn data(len: usize) -> Vec<f32> {
    (0..len).map(|i| (i.wrapping_mul(7919) % 1013) as f32 * 0.01 - 5.0).collect()
}
