//! Matching pursuit scored per start and by matmul (`MpScore`) finds the same matches.

use dspk_ops::base::ComputeTarget;
use dspk_ops::linalg::{Atom, MatchingPursuitOptions, MpScore, matching_pursuit_with};

/// A deterministic pseudo-random value in `[-0.5, 0.5)`.
fn noise(i: usize) -> f32 {
    ((i.wrapping_mul(2_654_435_761) >> 7) % 10_000) as f32 / 10_000.0 - 0.5
}

#[test]
fn matmul_scoring_finds_the_per_start_matches() {
    let (channels, samples, len, units, per_unit) = (24usize, 4_000usize, 40usize, 10usize, 6usize);
    let unit_channels: Vec<Vec<usize>> =
        (0..units).map(|u| (0..per_unit).map(|j| (u * 2 + j) % channels).collect()).collect();
    let unit_rows: Vec<Vec<f32>> = (0..units)
        .map(|u| {
            (0..per_unit * len)
                .map(|e| {
                    let (j, i) = (e / len, e % len);
                    let t = i as f32 / len as f32;
                    (1.0 + j as f32 * 0.3) * (-(t - 0.4).powi(2) * 40.0).exp() * if u % 2 == 0 { -8.0 } else { 6.0 }
                        + noise(u * 1000 + e) * 0.5
                })
                .collect()
        })
        .collect();
    let mut data: Vec<f32> = (0..channels * samples).map(|i| noise(i) * 0.4).collect();
    for n in 0..60 {
        let (u, start) = (n % units, 50 + n * 61);
        for (j, &c) in unit_channels[u].iter().enumerate() {
            for i in 0..len {
                data[c * samples + start + i] += unit_rows[u][j * len + i];
            }
        }
    }
    let atoms: Vec<Atom<'_>> = (0..units).map(|u| Atom { channels: &unit_channels[u], rows: &unit_rows[u] }).collect();
    let options = MatchingPursuitOptions { min_scale: 0.5, max_scale: 2.0, min_explained_energy: 50.0, max_passes: 4 };
    for target in ComputeTarget::for_tests() {
        let Ok(client) = target.client() else { continue };
        let a = matching_pursuit_with(&client, &data, channels, samples, &atoms, len, &options, MpScore::PerStart);
        let b = matching_pursuit_with(&client, &data, channels, samples, &atoms, len, &options, MpScore::Matmul);
        assert!(a.len() >= 50, "{}: {} matches", target.name(), a.len());
        let key = |m: &dspk_ops::linalg::Match| (m.atom, m.start);
        assert_eq!(a.iter().map(key).collect::<Vec<_>>(), b.iter().map(key).collect::<Vec<_>>(), "{}", target.name());
        for (x, y) in a.iter().zip(&b) {
            assert!((x.scale - y.scale).abs() < 1e-3 * x.scale.abs().max(1.0), "{}: {x:?} vs {y:?}", target.name());
        }
    }
}
