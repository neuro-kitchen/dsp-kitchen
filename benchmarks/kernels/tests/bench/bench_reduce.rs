//! Timings of per-channel reductions (median-|x| noise estimate) and of a channel-major ↔
//! time-major transpose (ours against cubecl-std's strided copy) at sorter sizes, on the discrete
//! and the integrated GPU (wgpu); per-row mean and std, tree against plane shuffles (cuda and wgpu,
//! `DSPK_TEST_RUNTIMES`). Ignored by default:
//!
//! ```text
//! cargo test -p dspk-benchmarks --release --test bench -- --ignored --nocapture bench_reduce::
//! ```

use cubecl::device::{WgpuDevice, WgpuDeviceKind};
use cubecl::prelude::*;
use cubecl::zspace::{Shape, Strides};
use dspk_benchmarks::Report;
use dspk_ops::base::compute::bench::time_device;
use dspk_ops::core::buffer;
use dspk_ops::math::execute_channel_noise_std;

/// Timed runs per case (after the warm-up).
const ITERATIONS: usize = 5;
/// Samples of one detection window (2 s at 30 kHz).
const WINDOW: usize = 60_000;
/// Channel counts: Neuropixels, HD-EMG grid, a tetrode-sized probe.
const CHANNELS: [usize; 3] = [384, 64, 4];

fn data(len: usize) -> Vec<f32> {
    (0..len).map(|i| ((i * 7919) % 1013) as f32 * 0.01 - 5.0).collect()
}

fn bench(device: &str, client: &Client, report: &mut Report) {
    for c in CHANNELS {
        let x = buffer::upload(client, &data(c * WINDOW));
        let t = time_device(client, ITERATIONS, || {
            execute_channel_noise_std::<f32>(client, &x, c, WINDOW, 0..WINDOW);
        });
        println!("{device:>10} | median |x| {c}x{WINDOW:<22} | {:>10.3} ms", t.as_secs_f64() * 1e3);
        report.case(&format!("median |x|, {c} channels"), &[c, WINDOW], t.as_secs_f64() * 1e3, &[]);

        let out = buffer::empty::<f32>(client, c * WINDOW);
        let t =
            time_device(client, ITERATIONS, || dspk_ops::core::layout::transpose::<f32>(client, &x, &out, c, WINDOW));
        println!("{device:>10} | transpose (ours) {c}x{WINDOW:<16} | {:>10.3} ms", t.as_secs_f64() * 1e3);
        report.case(&format!("transpose (ours), {c} channels"), &[c, WINDOW], t.as_secs_f64() * 1e3, &[]);
        let elem = f32::elem_type_native();
        let t = time_device(client, ITERATIONS, || {
            // A transposed view of the input ([cols, rows], strides [1, cols]) copied contiguously
            let input = unsafe {
                TensorBinding::from_raw_parts(x.clone(), Strides::new(&[1, WINDOW]), Shape::new([WINDOW, c]))
            };
            let output =
                unsafe { TensorBinding::from_raw_parts(out.clone(), Strides::new(&[c, 1]), Shape::new([WINDOW, c])) };
            cubecl::std::tensor::copy_into(client, input, output, elem);
        });
        println!("{device:>10} | transpose (cubecl-std) {c}x{WINDOW:<10} | {:>10.3} ms", t.as_secs_f64() * 1e3);
        report.case(&format!("transpose (cubecl-std), {c} channels"), &[c, WINDOW], t.as_secs_f64() * 1e3, &[]);
    }
}

#[test]
#[ignore = "benchmark: run with --ignored --nocapture"]
fn bench_reductions() {
    for (name, kind) in [("dGPU", WgpuDeviceKind::DiscreteGpu(0)), ("iGPU", WgpuDeviceKind::IntegratedGpu(0))] {
        let mut report = Report::new(
            "kernels/reduce",
            &format!("wgpu {name}"),
            &format!("median of {ITERATIONS} launches after a warm-up; windows of {WINDOW} samples"),
        );
        bench(name, &dspk_ops::base::compute::open_device(cubecl::Device::Wgpu(WgpuDevice::new(kind))), &mut report);
        report.write().expect("writing the record");
    }
}

/// Per-row mean and standard deviation (`.tasks/next/57_dspk-ops-kernels.md`, item 4): the cube's
/// partial moments merged in a shared-memory tree against plane shuffles (where the runtime has
/// plane operations), at the callers' shapes: channels × window (stats, covariance, kilosort's
/// delays), features × points (k-means' scaling) and one long row (the GMM's log-likelihood).
#[test]
#[ignore = "benchmark: run with --ignored --nocapture"]
fn row_mean_std() {
    use dspk_ops::base::ComputeTarget;
    use dspk_ops::core::reduce::{RowReduce, row_mean_std_with};
    for target in ComputeTarget::for_tests() {
        let Ok(client) = target.client() else {
            continue;
        };
        if !RowReduce::Plane.supported(&client) {
            println!("\n{} — no plane operations", target.name());
            continue;
        }
        println!("\n{} — row mean and std", target.name());
        let mut record = Report::new(
            "kernels/row-mean-std",
            target.name(),
            &format!(
                "row_mean_std, shared-memory tree against plane shuffles; median of {ITERATIONS} launches after a warm-up"
            ),
        );
        for (rows, cols) in [(384usize, WINDOW), (64, WINDOW), (4, WINDOW), (32, 200_000), (1, 50_000), (1, 1_000_000)]
        {
            let x = buffer::upload(&client, &data(rows * cols));
            let (mean, std) = (buffer::empty::<f32>(&client, rows), buffer::empty::<f32>(&client, rows));
            for way in [RowReduce::Tree, RowReduce::Plane] {
                let t = time_device(&client, ITERATIONS, || {
                    row_mean_std_with::<f32>(&client, way, &x, &mean, &std, rows, cols);
                });
                let label = format!("{rows:4} x {cols:<8} {way:?}");
                println!("  {label:32} {:8.3} ms", t.as_secs_f64() * 1e3);
                record.case(&label, &[rows, cols], t.as_secs_f64() * 1e3, &[]);
            }
        }
        record.write().expect("writing the record");
    }
}
