//! A synthetic recording with known units, and how well a sort finds them.

use dspk_ops::base::RecordingSource;
use dspk_ops::base::recording::synthetic::{SyntheticParams, SyntheticRecording};
use dspk_synapse::probe::SensorLayout;

/// 32 channels on a line 25 µm apart, 30 s, 6 well-separated units.
pub fn synthetic() -> (SyntheticRecording, SensorLayout) {
    let params = SyntheticParams {
        channels: 32,
        duration_sec: 30.0,
        line_noise_uv: 0.0,
        units: 6,
        drift_channels: 0.0,
        ..Default::default()
    };
    let rec = SyntheticRecording::new(params).expect("synthetic recording");
    let ids: Vec<usize> = (0..32).collect();
    let pos: Vec<[f32; 2]> = (0..32).map(|c| [0.0, 25.0 * c as f32]).collect();
    let probe = SensorLayout::from_channel_arrays("linear", &ids, &pos, &[0; 32]).expect("probe");
    (rec, probe)
}

/// Best accuracy of each true unit against the `n_units` sorted ones, spikes within 30 samples
/// matching: `matches / (n_true + n_sorted − matches)`.
pub fn accuracies(rec: &SyntheticRecording, samples: &[u64], units: &[u32], n_units: usize) -> Vec<f64> {
    let total = rec.info().samples;
    let accuracy = |truth: &[u64], unit: u32| {
        let mut mine: Vec<u64> = samples.iter().zip(units).filter(|&(_, &u)| u == unit).map(|(&s, _)| s).collect();
        mine.sort_unstable();
        let (mut j, mut hits) = (0usize, 0usize);
        for &t in truth {
            while j < mine.len() && mine[j] + 30 < t {
                j += 1;
            }
            if j < mine.len() && mine[j] <= t + 30 {
                hits += 1;
                j += 1;
            }
        }
        hits as f64 / (truth.len() + mine.len() - hits) as f64
    };
    (0..rec.unit_count())
        .map(|g| {
            let truth = rec.spike_times(g, 0..total);
            (0..n_units as u32).map(|u| accuracy(&truth, u)).fold(0.0, f64::max)
        })
        .collect()
}
