//! The sorter-independent result of a run: amplitudes are the matching's scale times the template's
//! trough on its main channel (whitened units), locations that channel's position.

use dspk_synapse::metrics::{CompositeScoreOptions, RefractoryOptions};
use dspk_synapse::sorter::result::{AmplitudeScale, SorterResult};
use dspk_synapse::templates::Templates;
use dspk_synapse::types::WaveformTemplate;

/// A run's units, as [`Self::sorter_result`] needs them.
pub struct UnitsView<'a> {
    pub sorter: &'a str,
    pub sample_rate_hz: f64,
    pub total_samples: u64,
    pub spike_samples: &'a [u64],
    pub spike_units: &'a [u32],
    pub spike_scalings: &'a [f32],
    pub templates: &'a Templates,
    pub positions: &'a [[f32; 2]],
}

/// Main channel of each unit: its template's deepest trough.
pub fn main_channels(t: &Templates) -> Vec<usize> {
    (0..t.len())
        .map(|u| {
            let tp = &t.data[u * t.width * t.channels..(u + 1) * t.width * t.channels];
            (0..t.width * t.channels).fold(0usize, |b, e| if tp[e] < tp[b] { e } else { b }) % t.channels
        })
        .collect()
}

impl UnitsView<'_> {
    /// One unit per template.
    pub fn sorter_result(&self) -> SorterResult {
        let t = self.templates;
        let (n_units, w, m) = (t.len(), t.width, t.channels);
        let main = main_channels(t);
        let mut counts = vec![0usize; n_units];
        self.spike_units.iter().for_each(|&u| counts[u as usize] += 1);
        let trough: Vec<f32> = (0..n_units)
            .map(|u| (0..w).map(|s| t.data[(u * w + s) * m + main[u]]).fold(f32::INFINITY, f32::min))
            .collect();
        let templates = (0..n_units)
            .map(|u| {
                let chans: Vec<usize> = (0..m).filter(|&c| t.sparsity[u * m + c]).collect();
                (!chans.is_empty()).then(|| {
                    let mean: Vec<f32> =
                        chans.iter().flat_map(|&c| (0..w).map(move |s| t.data[(u * w + s) * m + c])).collect();
                    let sd = vec![0.0; chans.len() * w];
                    WaveformTemplate::with_count(chans, w, counts[u].max(1), mean, sd)
                })
            })
            .collect();
        let location = |&u: &u32| {
            let [x, y] = self.positions[main[u as usize]];
            [x, y, 0.0]
        };
        SorterResult {
            sorter: self.sorter.into(),
            sample_rate_hz: self.sample_rate_hz,
            total_samples: self.total_samples,
            n_units,
            spike_samples: self.spike_samples.to_vec(),
            spike_units: self.spike_units.to_vec(),
            spike_amplitudes: self
                .spike_units
                .iter()
                .zip(self.spike_scalings)
                .map(|(&u, &a)| a * trough[u as usize])
                .collect(),
            spike_locations: self.spike_units.iter().map(location).collect(),
            templates,
            amplitude_scale: AmplitudeScale::Whitened,
            label_refractory: RefractoryOptions::default(),
            composite: CompositeScoreOptions::default(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn amplitudes_and_locations_come_from_the_main_channel() {
        // One unit, 2 samples × 2 channels: trough −4 on channel 1
        let templates = Templates {
            unit_ids: vec![3],
            width: 2,
            channels: 2,
            data: vec![-1.0, -4.0, 0.5, 2.0],
            sparsity: vec![false, true],
        };
        let view = UnitsView {
            sorter: "test",
            sample_rate_hz: 1000.0,
            total_samples: 100,
            spike_samples: &[10, 20],
            spike_units: &[0, 0],
            spike_scalings: &[1.0, 0.5],
            templates: &templates,
            positions: &[[0.0, 0.0], [5.0, 7.0]],
        };
        assert_eq!(main_channels(&templates), [1]);
        let r = view.sorter_result();
        assert_eq!((r.n_units, r.spike_amplitudes), (1, vec![-4.0, -2.0]));
        assert_eq!(r.spike_locations, vec![[5.0, 7.0, 0.0]; 2]);
        let t = r.templates[0].as_ref().unwrap();
        assert_eq!((&t.channel_ids[..], &t.mean[..], t.count), (&[1][..], &[-4.0, 2.0][..], 2));
    }
}
