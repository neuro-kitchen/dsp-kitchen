//! Host → device upload strategies for one detection window (384 channels × 60 000 `f32`,
//! 92 MB), each ending in a device sync. Ignored by default:
//!
//! ```text
//! cargo test -p dspk-benchmarks --profile validate --test bench -- --ignored --nocapture bench_upload::
//! ```

use std::time::Instant;

use cubecl::bytes::Bytes;
use cubecl::prelude::*;
use dspk_benchmarks::Report;
use dspk_ops::base::compute::bench::sync;

const CHANNELS: usize = 384;
const WINDOW: usize = 60_000;
/// Timed uploads per strategy (after one warm-up).
const ITERATIONS: usize = 5;

fn time(client: &Client, mut f: impl FnMut()) -> f64 {
    f();
    sync(client);
    let start = Instant::now();
    for _ in 0..ITERATIONS {
        f();
        sync(client);
    }
    start.elapsed().as_secs_f64() * 1e3 / ITERATIONS as f64
}

#[test]
#[ignore = "benchmark: run with --ignored --nocapture"]
fn bench_uploads() {
    // Every runtime the tests run on (`DSPK_TEST_RUNTIMES`), opened through dspk
    for target in dspk_ops::base::ComputeTarget::for_tests() {
        println!("{}:", target.name());
        let mut report = Report::new(
            "kernels/upload",
            target.name(),
            &format!(
                "one {CHANNELS} × {WINDOW} float32 window per upload, each ending in a device sync; mean of {ITERATIONS} after a warm-up"
            ),
        );
        uploads(&target.client().expect("compiled-in runtime"), &mut report);
        report.write().expect("writing the record");
    }
}

fn uploads(client: &Client, record: &mut Report) {
    let client = client.clone();
    let x: Vec<f32> = (0..CHANNELS * WINDOW).map(|i| (i % 1013) as f32).collect();
    let bytes = x.len() * size_of::<f32>();
    let mut report = |name: &str, ms: f64| {
        println!("{name:<38} | {ms:>8.2} ms | {:>6.2} GB/s", bytes as f64 / ms / 1e6);
        record.case(name, &[CHANNELS, WINDOW], ms, &[("gb_per_s", bytes as f64 / ms / 1e6)]);
    };

    report("(a) create_from_slice (new buffer)", time(&client, || drop(client.create_from_slice(f32::as_bytes(&x)))));
    report(
        "(b) create(Bytes) (new buffer, owned)",
        time(&client, || drop(client.create(Bytes::from_elems(x.clone())))),
    );
    let persistent = client.empty(bytes);
    report(
        "(c) write into a persistent buffer",
        time(&client, || client.write(&persistent, Bytes::from_elems(x.clone()))),
    );
}

/// Several buffers sent or read in one call against one call each, and a file's bytes sent through
/// cubecl's file-backed `Bytes` (read into RAM when first used) and its staging (pinned) memory.
#[test]
#[ignore = "benchmark: run with --ignored --nocapture"]
fn bench_batches() {
    const PARTS: usize = 8;
    const PART: usize = 32 * 60_000;
    let path = std::env::temp_dir().join(format!("dspk-bench-upload-{}.bin", std::process::id()));
    let x: Vec<f32> = (0..PART).map(|i| (i % 1013) as f32).collect();
    std::fs::write(&path, f32::as_bytes(&x)).expect("writing the file");
    for target in dspk_ops::base::ComputeTarget::for_tests() {
        let client = target.client().expect("compiled-in runtime");
        println!("{}:", target.name());
        let mut record = Report::new(
            "kernels/transfer-batches",
            target.name(),
            &format!(
                "{PARTS} buffers of {PART} float32 sent and read, one call each or one for all; mean of {ITERATIONS}"
            ),
        );
        let mut report = |name: &str, ms: f64| {
            println!("{name:<38} | {ms:>8.2} ms");
            record.case(name, &[PARTS, PART], ms, &[]);
        };
        use dspk_ops::core::buffer;
        let size = size_of_val(x.as_slice()) as u64;
        report("send, one call each", time(&client, || (0..PARTS).for_each(|_| drop(buffer::upload(&client, &x)))));
        report("send, one call", time(&client, || drop(buffer::upload_many(&client, vec![x.clone(); PARTS]))));
        report(
            "send, read from a file first",
            time(&client, || {
                (0..PARTS).for_each(|_| drop(client.create(Bytes::from_elems(std::fs::read(&path).unwrap()))))
            }),
        );
        report(
            "send, file-backed Bytes",
            time(&client, || (0..PARTS).for_each(|_| drop(client.create(Bytes::from_file(&path, size, 0))))),
        );
        report(
            "send, file-backed Bytes, staged",
            time(&client, || {
                let mut parts: Vec<Bytes> = (0..PARTS).map(|_| Bytes::from_file(&path, size, 0)).collect();
                client.staging(parts.iter_mut(), false);
                parts.into_iter().for_each(|b| drop(client.create(b)));
            }),
        );
        let from_file = client.create(Bytes::from_file(&path, size, 0));
        assert_eq!(buffer::download::<f32>(&client, from_file), x, "file-backed bytes");
        let handles = buffer::upload_many(&client, vec![x.clone(); PARTS]);
        for (h, got) in handles.iter().zip(buffer::download_many::<f32>(&client, handles.clone())) {
            assert_eq!(buffer::download::<f32>(&client, h.clone()), got);
            assert_eq!(got, x);
        }
        report(
            "read, one call each",
            time(&client, || handles.iter().for_each(|h| drop(buffer::download::<f32>(&client, h.clone())))),
        );
        report("read, one call", time(&client, || drop(buffer::download_many::<f32>(&client, handles.clone()))));
        record.write().expect("writing the record");
    }
    let _ = std::fs::remove_file(&path);
}

/// Device → host: one processed curation window (385 × 30 000 `f32`, 46 MB) read back, as the
/// preview does (`download_prefix_async`), the blocking `download`, and the runtime's read alone
/// (no copy into a `Vec`).
#[test]
#[ignore = "benchmark: run with --ignored --nocapture"]
fn bench_downloads() {
    const N: usize = 385 * 30_000;
    for target in dspk_ops::base::ComputeTarget::for_tests() {
        println!("{}:", target.name());
        let mut record = Report::new(
            "kernels/download",
            target.name(),
            &format!("one 385 × 30 000 float32 window read back; mean of {ITERATIONS} after a warm-up"),
        );
        let client = target.client().expect("compiled-in runtime");
        let x: Vec<f32> = (0..N).map(|i| (i % 1013) as f32).collect();
        let bytes = N * size_of::<f32>();
        let device = client.create_from_slice(f32::as_bytes(&x));
        let mut report = |name: &str, ms: f64| {
            println!("{name:<38} | {ms:>8.2} ms | {:>6.2} GB/s", bytes as f64 / ms / 1e6);
            record.case(name, &[N], ms, &[("gb_per_s", bytes as f64 / ms / 1e6)]);
        };
        use dspk_ops::core::buffer;
        report("(a) download (blocking)", time(&client, || drop(buffer::download::<f32>(&client, device.clone()))));
        report(
            "(b) download_prefix_async (preview)",
            time(&client, || {
                drop(cubecl::future::block_on(buffer::download_prefix_async::<f32>(&client, device.clone(), N)))
            }),
        );
        report("(c) read_one (no Vec copy)", time(&client, || drop(client.read_one_unchecked(device.clone()))));
        report(
            "(d) read_one, bytes touched in place",
            time(&client, || {
                let b = client.read_one_unchecked(device.clone());
                std::hint::black_box(b.iter().step_by(4096).fold(0u8, |a, &v| a ^ v));
            }),
        );
        report(
            "(e) read_one, try_into_vec",
            time(&client, || {
                let b = client.read_one_unchecked(device.clone());
                match b.try_into_vec::<f32>() {
                    Ok(v) => drop(std::hint::black_box(v)),
                    Err(b) => drop(std::hint::black_box(f32::from_bytes(&b).to_vec())),
                }
            }),
        );
        let mut reused = Vec::new();
        report(
            "(f) download_prefix_into_async, reused",
            time(&client, || {
                cubecl::future::block_on(buffer::download_prefix_into_async::<f32>(
                    &client,
                    device.clone(),
                    N,
                    &mut reused,
                ))
                .unwrap()
            }),
        );
        let ok = client.read_one_unchecked(device.clone()).try_into_vec::<f32>().is_ok();
        println!("    try_into_vec without a copy: {ok}");
        record.write().expect("writing the record");
    }
}
