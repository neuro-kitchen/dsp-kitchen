//! NEO and adaptive spike detection: the host's against the device's (trace already there).
//!
//! ```text
//! cargo test -p dspk-benchmarks --profile validate --test bench -- --ignored --nocapture bench_detect::
//! ```

use std::time::Instant;

use dspk_benchmarks::Report;
use dspk_ops::base::ComputeTarget;
use dspk_ops::core::buffer;
use dspk_ops::events::detect::{
    AdaptiveThresholdDetector, DetectPlace, NeoSpikeDetector, SpikeDetector, detect_spikes_adaptive_with,
    detect_spikes_neo, detect_spikes_neo_with, execute_detect_spikes_adaptive, execute_detect_spikes_neo,
};

const ITERATIONS: usize = 5;
const FS: f64 = 30_000.0;

fn median_ms(mut f: impl FnMut() -> usize) -> (f64, usize) {
    let found = f();
    let mut t: Vec<f64> = (0..ITERATIONS)
        .map(|_| {
            let s = Instant::now();
            f();
            s.elapsed().as_secs_f64() * 1e3
        })
        .collect();
    t.sort_by(f64::total_cmp);
    (t[ITERATIONS / 2], found)
}

#[test]
#[ignore = "benchmark: run with --ignored --nocapture"]
fn neo_and_adaptive() {
    for target in ComputeTarget::for_tests() {
        let Ok(client) = target.client() else { continue };
        let mut record = Report::new(
            "kernels/detect",
            target.name(),
            &format!("NEO and adaptive detection, host against device; median of {ITERATIONS} calls"),
        );
        println!("\n{}", target.name());
        for (channels, samples) in [(32usize, 60_000usize), (384, 60_000)] {
            let mut noise = super::bench_cluster::gaussian();
            let mut x: Vec<f32> = (0..channels * samples).map(|_| 5.0 * noise()).collect();
            for ch in 0..channels {
                for t in (200 + 37 * (ch % 16)..samples - 5).step_by(700) {
                    x[ch * samples + t] -= 90.0;
                    x[ch * samples + t + 1] += 35.0;
                }
            }
            let trace = buffer::upload(&client, &x);
            let (neo, adaptive) = (NeoSpikeDetector::default(), AdaptiveThresholdDetector::default());
            let mut case = |name: &str, f: &mut dyn FnMut() -> usize| {
                let (ms, found) = median_ms(f);
                let label = format!("{channels} × {samples} {name}");
                println!("  {label:34} {ms:9.2} ms  {found} spikes");
                record.case(&label, &[channels, samples], ms, &[("spikes", found as f64)]);
            };
            case("neo host", &mut || detect_spikes_neo(&x, channels, samples, FS, &neo).len());
            case("neo device", &mut || execute_detect_spikes_neo(&client, &trace, channels, samples, FS, &neo).len());
            case("neo device, with upload", &mut || {
                detect_spikes_neo_with(&client, &x, channels, samples, FS, &neo, DetectPlace::Device).len()
            });
            let host = detect_spikes_neo(&x, channels, samples, FS, &neo);
            let device = execute_detect_spikes_neo(&client, &trace, channels, samples, FS, &neo);
            let missing = host.iter().filter(|s| !device.contains(s)).take(5).collect::<Vec<_>>();
            let extra = device.iter().filter(|s| !host.contains(s)).take(5).collect::<Vec<_>>();
            println!("    neo, first differences: host only {missing:?}, device only {extra:?}");
            // Whole numbers, as an int16 recording holds: flat peaks are common
            let whole: Vec<f32> = x.iter().map(|v| v.round()).collect();
            let on_device = buffer::upload(&client, &whole);
            let differ = |a: Vec<dspk_ops::events::detect::SpikeEvent>,
                          b: Vec<dspk_ops::events::detect::SpikeEvent>| {
                let key = |s: &dspk_ops::events::detect::SpikeEvent| (s.channel_id, s.sample_index);
                let (a, b): (std::collections::HashSet<_>, std::collections::HashSet<_>) =
                    (a.iter().map(key).collect(), b.iter().map(key).collect());
                (a.len(), a.difference(&b).count(), b.difference(&a).count())
            };
            println!(
                "    whole numbers (host spikes, host only, device only): neo {:?}, adaptive {:?}",
                differ(
                    detect_spikes_neo(&whole, channels, samples, FS, &neo),
                    execute_detect_spikes_neo(&client, &on_device, channels, samples, FS, &neo)
                ),
                differ(
                    adaptive.detect(&whole, channels, samples, FS).unwrap(),
                    execute_detect_spikes_adaptive(&client, &on_device, channels, samples, FS, &adaptive)
                ),
            );
            case("adaptive host", &mut || adaptive.detect(&x, channels, samples, FS).unwrap().len());
            case("adaptive device", &mut || {
                execute_detect_spikes_adaptive(&client, &trace, channels, samples, FS, &adaptive).len()
            });
            case("adaptive device, with upload", &mut || {
                detect_spikes_adaptive_with(&client, &x, channels, samples, FS, &adaptive, DetectPlace::Device)
                    .unwrap()
                    .len()
            });
        }
        record.write().expect("writing the record");
    }
}
