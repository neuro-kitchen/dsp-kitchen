//! Template matching by greedy matching pursuit with bounded amplitudes: dspk-ops' matching
//! pursuit ([`dspk_ops::linalg::matching_pursuit`](mod@dspk_ops::linalg::matching_pursuit)) on a dictionary of unit templates, a match
//! reported at its template's trough. Implements `crate::types::SpikeMatcher`.

use cubecl::prelude::*;
use dspk_ops::base::DspResult;
use dspk_ops::linalg::{Atom, MatchingPursuitOptions, matching_pursuit};

use crate::types::{MatchedSpike, SpikeMatcher, WaveformTemplate};

/// Deconvolves multi-channel continuous data against a dictionary of `WaveformTemplate`s on
/// `client`'s runtime.
///
/// Each template row is compared with the recording channel it belongs to
/// (`channel_ids`); rows on channels outside the recording are ignored. All templates must have the
/// same length. A match starting at sample `s` is reported at its trough, `s + trough_index`.
pub fn match_spikes_matching_pursuit(
    client: &Client,
    data: &[f32],
    channels: usize,
    samples: usize,
    templates: &[WaveformTemplate],
    settings: &MatchingPursuitMatcher,
) -> Vec<MatchedSpike> {
    let Some(first) = templates.first() else { return Vec::new() };
    let len = first.num_samples;
    assert!(templates.iter().all(|t| t.num_samples == len), "templates must share one length");
    let atoms: Vec<Atom<'_>> = templates.iter().map(|t| Atom { channels: &t.channel_ids, rows: &t.mean }).collect();
    let options = MatchingPursuitOptions {
        min_scale: settings.min_amplitude_scale,
        max_scale: settings.max_amplitude_scale,
        min_explained_energy: settings.min_explained_energy,
        max_passes: settings.max_passes,
    };
    let mut matched: Vec<MatchedSpike> = matching_pursuit(client, data, channels, samples, &atoms, len, &options)
        .into_iter()
        .map(|m| MatchedSpike {
            unit_id: m.atom,
            sample_index: (m.start + templates[m.atom].trough_index) as u64,
            subsample_lag: m.subsample_lag,
            amplitude_scale: m.scale,
            score: m.score,
        })
        .collect();
    matched.sort_by_key(|m| m.sample_index);
    matched
}

/// Matching-pursuit template matcher implementing [`SpikeMatcher`].
#[derive(Debug, Clone, Copy)]
pub struct MatchingPursuitMatcher {
    /// Amplitude scale range a template may be fitted with.
    pub min_amplitude_scale: f32,
    pub max_amplitude_scale: f32,
    /// Energy reduction (µV², so it depends on the signal's scale) a match must explain.
    pub min_explained_energy: f32,
    /// Matching passes (overlapping spikes are resolved in later passes).
    pub max_passes: usize,
}

/// Defaults of [`MatchingPursuitMatcher`]: amplitudes within `0.65 – 1.45` of the template, 4
/// passes, and an energy floor of 500 µV² — tuned for µV extracellular recordings; rescale it with
/// the data (it grows with the square of the amplitude unit).
pub const DEFAULT_MIN_AMPLITUDE_SCALE: f32 = 0.65;
pub const DEFAULT_MAX_AMPLITUDE_SCALE: f32 = 1.45;
pub const DEFAULT_MIN_EXPLAINED_ENERGY_UV2: f32 = 500.0;
pub const DEFAULT_MAX_PASSES: usize = 4;

impl Default for MatchingPursuitMatcher {
    fn default() -> Self {
        Self {
            min_amplitude_scale: DEFAULT_MIN_AMPLITUDE_SCALE,
            max_amplitude_scale: DEFAULT_MAX_AMPLITUDE_SCALE,
            min_explained_energy: DEFAULT_MIN_EXPLAINED_ENERGY_UV2,
            max_passes: DEFAULT_MAX_PASSES,
        }
    }
}

impl SpikeMatcher for MatchingPursuitMatcher {
    fn match_spikes(
        &self,
        client: &Client,
        data: &[f32],
        channels: usize,
        samples: usize,
        templates: &[WaveformTemplate],
    ) -> DspResult<Vec<MatchedSpike>> {
        Ok(match_spikes_matching_pursuit(client, data, channels, samples, templates, self))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dspk_ops::base::compute::{ComputeTarget, ComputeTask};

    /// Matches on every compiled-in runtime (each result checked by the caller).
    fn match_everywhere(
        raw: &[f32],
        channels: usize,
        samples: usize,
        templates: &[WaveformTemplate],
        max_scale: f32,
        floor: f32,
    ) -> Vec<Vec<MatchedSpike>> {
        struct Task<'a>(&'a [f32], usize, usize, &'a [WaveformTemplate], f32, f32);
        impl ComputeTask for Task<'_> {
            type Output = Vec<MatchedSpike>;
            fn run(self, client: Client) -> Vec<MatchedSpike> {
                let min_scale = 2.0 - self.4;
                let settings = MatchingPursuitMatcher {
                    min_amplitude_scale: min_scale,
                    max_amplitude_scale: self.4,
                    min_explained_energy: self.5,
                    max_passes: 4,
                };
                match_spikes_matching_pursuit(&client, self.0, self.1, self.2, self.3, &settings)
            }
        }
        let targets = ComputeTarget::for_tests();
        assert!(!targets.is_empty(), "no CubeCL runtime compiled in");
        targets
            .into_iter()
            .map(|t| t.run(Task(raw, channels, samples, templates, max_scale, floor)).expect("runtime"))
            .collect()
    }

    #[test]
    fn test_omp_resolves_two_colliding_spikes() {
        let channels = 2;
        let t_len = 20;
        let samples = 200;

        // Unit 0 strong on channel 0, Unit 1 strong on channel 1
        let mut mean0 = vec![0.0f32; channels * t_len];
        let mut mean1 = vec![0.0f32; channels * t_len];
        for i in 0..t_len {
            let x = (i as f32 - 10.0) / 1.5;
            let wave = -100.0 * (1.0 - 0.35 * x * x) * (-0.5 * x * x).exp();
            mean0[i] = wave;
            mean0[t_len + i] = wave * 0.25;

            mean1[i] = wave * 0.20;
            mean1[t_len + i] = wave * 1.10;
        }

        let templates = vec![
            WaveformTemplate::new(vec![0, 1], t_len, mean0.clone(), vec![1.0; channels * t_len]),
            WaveformTemplate::new(vec![0, 1], t_len, mean1.clone(), vec![1.0; channels * t_len]),
        ];

        // Inject BOTH Unit 0 at s=80 and Unit 1 at s=84 (overlapping by 16 of 20 samples!)
        let mut raw = vec![0.0f32; channels * samples];
        for c in 0..channels {
            for i in 0..t_len {
                raw[c * samples + 80 + i] += mean0[c * t_len + i];
                raw[c * samples + 84 + i] += mean1[c * t_len + i];
            }
        }

        for matched in match_everywhere(&raw, channels, samples, &templates, 1.3, 1000.0) {
            assert_eq!(matched.len(), 2);
            // Reported at the trough (sample 10 of the template), not the template centre.
            assert_eq!(templates[0].trough_index, 10);
            assert_eq!(matched[0].unit_id, 0);
            assert_eq!(matched[0].sample_index, 90);
            assert_eq!(matched[1].unit_id, 1);
            assert_eq!(matched[1].sample_index, 94);
        }
    }

    #[test]
    fn test_omp_uses_template_channels_and_reports_trough() {
        // 32-channel recording; unit 0 on channels 20-23, unit 1 on channels 24-27.
        let (channels, samples, t_len, trough) = (32usize, 1_000usize, 30usize, 10usize);
        let wave = |i: usize| {
            let x = (i as f32 - trough as f32) / 2.0;
            -100.0 * (1.0 - 0.3 * x * x) * (-0.5 * x * x).exp()
        };
        let template = |gains: [f32; 4], first: usize| {
            let mut mean = Vec::new();
            for g in gains {
                mean.extend((0..t_len).map(|i| g * wave(i)));
            }
            WaveformTemplate::new((first..first + 4).collect(), t_len, mean, vec![1.0; 4 * t_len])
        };
        let templates = vec![template([1.0, 0.6, 0.3, 0.1], 20), template([0.2, 1.0, 0.7, 0.4], 24)];
        assert_eq!(templates[0].trough_index, trough);

        let mut raw = vec![0.0f32; channels * samples];
        let events = [(0usize, 200usize), (1, 215), (0, 600), (1, 800)];
        for &(u, start) in &events {
            let t = &templates[u];
            for (r, &c) in t.channel_ids.iter().enumerate() {
                for (i, w) in t.row(r).iter().enumerate() {
                    raw[c * samples + start + i] += w;
                }
            }
        }
        // A large unrelated signal on channels 0-3 (where the old code looked) must not match.
        for c in 0..4 {
            for i in 0..t_len {
                raw[c * samples + 400 + i] += 3.0 * wave(i);
            }
        }

        let expected: Vec<(usize, u64)> = events.iter().map(|&(u, s)| (u, (s + trough) as u64)).collect();
        for matched in match_everywhere(&raw, channels, samples, &templates, 1.3, 1_000.0) {
            let got: Vec<(usize, u64)> = matched.iter().map(|m| (m.unit_id, m.sample_index)).collect();
            assert_eq!(got, expected);
        }
    }
}
