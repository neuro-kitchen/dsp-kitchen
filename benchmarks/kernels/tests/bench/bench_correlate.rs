//! The valid correlation of a recording block with one prototype (the matched filter's step,
//! SpyKING CIRCUS 2 and Tridesclous 2 detection): the plain loop against the same sum through the
//! FIR set (reversed taps, then a shift), autotuned and with each FIR choice fixed
//! (`.tasks/next/57_dspk-ops-kernels.md`, item 1).
//!
//! ```text
//! cargo test -p dspk-benchmarks --profile validate --test bench -- --ignored --nocapture bench_correlate::
//! ```

use cubecl::prelude::*;
use dspk_benchmarks::Report;
use dspk_ops::base::ComputeTarget;
use dspk_ops::base::compute::bench::time_device;
use dspk_ops::core::buffer;
use dspk_ops::filter::fir::{CorrelateKernel, FirKernel, execute_correlate_valid_with};

const ITERATIONS: usize = 7;
const CHANNELS: usize = 384;
/// 2 s at 30 kHz.
const SAMPLES: usize = 60_000;
/// Prototype lengths: 1, 2 and 4 ms at 30 kHz.
const LENS: [usize; 3] = [31, 61, 121];

fn bench(client: &Client, record: &mut Report) {
    let n = CHANNELS * SAMPLES;
    let x: Vec<f32> = (0..n).map(|i| ((i.wrapping_mul(7919)) % 1013) as f32 * 0.01 - 5.0).collect();
    let x = buffer::upload(client, &x);
    let widths: Vec<usize> = client.io_optimized_vector_sizes(4).filter(|&w| w > 1).collect();
    for len in LENS {
        let k: Vec<f32> = (0..len).map(|i| ((i * 37) % 17) as f32 * 0.01 - 0.08).collect();
        let k = buffer::upload(client, &k);
        let mut hows = vec![
            CorrelateKernel::Naive,
            CorrelateKernel::Fir(None),
            CorrelateKernel::Fir(Some(FirKernel::Direct)),
            CorrelateKernel::Fir(Some(FirKernel::Tiled)),
        ];
        hows.extend(widths.iter().map(|&width| CorrelateKernel::Fir(Some(FirKernel::Vectorized { width }))));
        if len >= 64 {
            hows.push(CorrelateKernel::Fir(Some(FirKernel::Fft)));
        }
        for how in hows {
            let t = time_device(client, ITERATIONS, || {
                execute_correlate_valid_with::<f32>(client, &x, CHANNELS, SAMPLES, &k, len, how);
            });
            let ms = t.as_secs_f64() * 1e3;
            let label = format!("len {len:3} {how:?}");
            println!("  {label:48} {ms:8.2} ms");
            record.case(&label, &[CHANNELS, SAMPLES, len], ms, &[]);
        }
    }
}

#[test]
#[ignore = "benchmark: run with --ignored --nocapture"]
fn correlate_valid() {
    for target in ComputeTarget::for_tests() {
        match target.client() {
            Ok(client) => {
                println!("\n{} — {CHANNELS} × {SAMPLES} float32", target.name());
                let mut record = Report::new(
                    "kernels/correlate",
                    target.name(),
                    &format!(
                        "valid correlation with one prototype on a {CHANNELS} × {SAMPLES} float32 block: the plain loop against the FIR set; median of {ITERATIONS} launches"
                    ),
                );
                bench(&client, &mut record);
                record.write().expect("writing the record");
            }
            Err(e) => println!("{}: skipped ({e})", target.name()),
        }
    }
}
