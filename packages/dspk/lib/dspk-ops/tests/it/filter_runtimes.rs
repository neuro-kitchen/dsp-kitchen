//! The SOS kernel gives the same result on every CubeCL runtime (one launch geometry, no
//! device-specific paths): every runtime compiled in, limited by `DSPK_TEST_RUNTIMES`.

use crate::common;

use common::*;
use cubecl::prelude::*;
use dspk_ops::filter::{DeviceFilter, FilterBand, FilterMode, FilterSpec};

fn run(client: &Client, spec: &FilterSpec, x: &[f64], channels: usize) -> Vec<f64> {
    let n = x.len();
    let data: Vec<f32> = (0..channels).flat_map(|_| x.iter().map(|v| *v as f32)).collect();
    let input = client.create_from_slice(f32::as_bytes(&data));
    let output = client.empty(data.len() * 4);
    let filter = DeviceFilter::<f32>::new(client, spec, 30_000.0).unwrap();
    let scratch = client.empty((filter.scratch_len(channels, n) * 4).max(4));
    let state = client.empty(channels * filter.state_len() * 4);
    filter.apply(client, &input, &output, &scratch, &state, channels, n);
    f32::from_bytes(&client.read_one_unchecked(output)).iter().map(|v| *v as f64).collect()
}

fn check(client: &Client) {
    let x = test_signal(20_000, 30_000.0);
    let scale = max_abs(&x);
    // 130 channels: more than one cube of 64 channels, not a multiple of it.
    let channels = 130;
    for mode in [FilterMode::Forward, FilterMode::ForwardBackward] {
        for spec in [FilterSpec::butterworth(5, FilterBand::Bandpass(300.0, 6000.0)), FilterSpec::notch(60.0, 30.0)] {
            let spec = spec.with_mode(mode);
            let sos = spec.design(30_000.0).unwrap();
            let expected = match mode {
                // Default FilterStart::Rest: sosfilt without zi
                FilterMode::Forward => sos.filter(&x, false),
                FilterMode::ForwardBackward => sos.filtfilt(&x, sos.settling_samples(1e-3).min(x.len() - 1)),
            };
            let got = run(client, &spec, &x, channels);
            for c in 0..channels {
                let err = max_abs_diff(&got[c * x.len()..(c + 1) * x.len()], &expected);
                assert!(err < 2e-5 * scale, "{} {spec:?} channel {c}: max error {err}", client.name());
            }
        }
    }
}

/// Every runtime the tests run on (`DSPK_TEST_RUNTIMES`), each opened through dspk.
#[test]
fn every_runtime() {
    for client in test_clients() {
        check(&client);
    }
}

/// The valid correlation through the FIR set (reversed taps, shifted) equals the plain loop, for
/// a short prototype (direct forms) and a long one (overlap-save in the set), on every runtime.
#[test]
fn correlation_through_the_fir_set_matches_the_plain_loop() {
    use dspk_ops::filter::fir::{CorrelateKernel, FirKernel, execute_correlate_valid_with};
    let (channels, samples) = (3usize, 2_000usize);
    let x: Vec<f32> = (0..channels * samples).map(|i| ((i * 7919) % 1013) as f32 * 0.01 - 5.0).collect();
    for target in dspk_ops::base::ComputeTarget::for_tests() {
        let Ok(client) = target.client() else { continue };
        let xd = dspk_ops::core::buffer::upload(&client, &x);
        for len in [7usize, 90] {
            let k: Vec<f32> = (0..len).map(|i| ((i * 37) % 17) as f32 * 0.05 - 0.4).collect();
            let kd = dspk_ops::core::buffer::upload(&client, &k);
            let read = |h: &cubecl::server::Handle| {
                <f32 as cubecl::prelude::CubeElement>::from_bytes(&client.read_one_unchecked(h.clone())).to_vec()
            };
            let naive = read(&execute_correlate_valid_with::<f32>(
                &client,
                &xd,
                channels,
                samples,
                &kd,
                len,
                CorrelateKernel::Naive,
            ));
            let mut kinds = vec![None, Some(FirKernel::Direct), Some(FirKernel::Tiled)];
            if len >= 64 {
                kinds.push(Some(FirKernel::Fft));
            }
            for fir in kinds {
                let got = read(&execute_correlate_valid_with::<f32>(
                    &client,
                    &xd,
                    channels,
                    samples,
                    &kd,
                    len,
                    CorrelateKernel::Fir(fir),
                ));
                let err = naive.iter().zip(&got).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(err < 2e-3, "{} len {len} {fir:?}: max error {err}", target.name());
                for c in 0..channels {
                    assert!(
                        got[c * samples + samples - len + 1..(c + 1) * samples].iter().all(|v| *v == 0.0),
                        "tail zero"
                    );
                }
            }
        }
    }
}
