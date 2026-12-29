//! What a run gives ([`Kilosort4Result`]) and its sorter-independent form.

use dspk_synapse::metrics::{CompositeScoreOptions, RefractoryOptions};
use dspk_synapse::probe::SensorLayout;
use dspk_synapse::sorter::result::{AmplitudeScale, SorterResult};
use dspk_synapse::types::{SortingOutput, WaveformTemplate};

use super::plan::FittedPreprocessing;
use crate::clustering::SpikeClusters;
use crate::detect::UniversalSpike;
use crate::learned::LearnedTemplates;
use crate::templates::UniversalTemplates;

/// Results of a Kilosort4-family run.
#[derive(Debug, Clone)]
pub struct Kilosort4Result {
    pub sorter: &'static str,
    /// Pass 1: preprocessing pipeline, whitening, channel delays, schedule and halos (reusable
    /// through [`RunPlan::fitted`](super::RunPlan::fitted)).
    pub fitted: FittedPreprocessing,
    pub templates: UniversalTemplates,
    pub spikes: Vec<UniversalSpike>,
    /// Units of the spikes (`clusters.labels[i]` is the unit of `spikes[i]`).
    pub clusters: SpikeClusters,
    /// The universal-template detections and their first clustering (from which the learned
    /// templates come); `spikes` are the learned-template matches.
    pub detected: Vec<UniversalSpike>,
    pub first_clusters: SpikeClusters,
    /// The units' templates aligned and merged: what learned-template matching would use.
    pub learned: LearnedTemplates,
    /// Global merges applied to the final units ([`Kilosort4Config::global_merge`](crate::Kilosort4Config::global_merge)).
    pub merges: usize,
    /// Spikes removed as duplicates ([`Kilosort4Config::duplicate_spike_ms`](crate::Kilosort4Config::duplicate_spike_ms)).
    pub duplicates: usize,
    /// The auto-correlogram test that labels units *good* (refractory) or *mua*.
    pub label_refractory: RefractoryOptions,
    /// The drift the run corrected ([`Kilosort4Config::drift`](crate::Kilosort4Config::drift)); `None` when it was off.
    pub drift: Option<crate::drift::DriftModel>,
    /// `(x, y)` µm of every template centre (`UniversalSpike::centre` indexes it).
    pub centre_positions: Vec<[f32; 2]>,
    /// Recording channel nearest to every template centre.
    pub centre_channels: Vec<usize>,
    pub sample_rate_hz: f64,
    pub total_samples: u64,
    /// Whether the run pinned its result-changing tuned choices ([`Kilosort4Config::reproducible`](crate::Kilosort4Config::reproducible)).
    pub reproducible: bool,
    /// The device the run used (runtime and the properties that shape its launches): reproducible
    /// runs give the same spikes on the same device.
    pub device: String,
}

impl Kilosort4Result {
    /// The run as a [`SorterResult`]: one unit per cluster ([`Kilosort4Result::clusters`]); spike
    /// locations are the response-weighted centre of mass `(x, y)` (µm); a unit's template is its
    /// mean PC features projected back through `wPCA` (`[channels, nt]`, whitened units) on the
    /// channels its spikes cover. Amplitudes are whitened σ ([`AmplitudeScale::Whitened`]).
    pub fn sorter_result(&self) -> SorterResult {
        let (clusters, n_centres) = (&self.clusters, self.centre_positions.len());
        let (nt, n_pcs, channels, n_units) = (self.templates.nt, clusters.n_pcs, clusters.channels, clusters.n_units);
        let kept: Vec<(&UniversalSpike, u32)> = self
            .spikes
            .iter()
            .zip(clusters.labels.iter().copied())
            .filter(|(s, u)| s.centre < n_centres && (*u as usize) < n_units)
            .collect();
        let mut counts = vec![0usize; n_units];
        kept.iter().for_each(|(_, u)| counts[*u as usize] += 1);
        SorterResult {
            sorter: self.sorter.to_string(),
            sample_rate_hz: self.sample_rate_hz,
            total_samples: self.total_samples,
            n_units,
            spike_samples: kept.iter().map(|(s, _)| s.sample as u64).collect(),
            spike_units: kept.iter().map(|(_, u)| *u).collect(),
            spike_amplitudes: kept.iter().map(|(s, _)| s.amplitude).collect(),
            spike_locations: kept.iter().map(|(s, _)| [s.x_um, s.y_um, 0.0]).collect(),
            templates: (0..n_units).map(|u| self.unit_waveform(u, nt, n_pcs, channels, counts[u])).collect(),
            amplitude_scale: AmplitudeScale::Whitened,
            label_refractory: self.label_refractory,
            composite: CompositeScoreOptions::default(),
        }
    }

    /// One unit per cluster, in [`SortingOutput`] form ([`Self::sorter_result`],
    /// [`SorterResult::to_sorting_output`]: primary channel, *good* / *mua* labels, composite score).
    pub fn to_sorting_output(&self, probe: Option<SensorLayout>) -> SortingOutput {
        let mut out = self.sorter_result().to_sorting_output(probe);
        out.drift = self.drift.as_ref().map(|m| m.estimate(self.total_samples, self.sample_rate_hz));
        out
    }

    /// Unit `u`'s waveform: its mean features `[channels, n_pcs]` times `wPCA` (`[n_pcs, nt]`), on
    /// the channels with any feature; `None` when it covers none.
    fn unit_waveform(
        &self,
        u: usize,
        nt: usize,
        n_pcs: usize,
        channels: usize,
        count: usize,
    ) -> Option<WaveformTemplate> {
        let feat = &self.clusters.templates[u * channels * n_pcs..(u + 1) * channels * n_pcs];
        let wpca = &self.templates.wpca;
        let covered: Vec<usize> =
            (0..channels).filter(|&ch| feat[ch * n_pcs..(ch + 1) * n_pcs].iter().any(|&v| v != 0.0)).collect();
        if covered.is_empty() {
            return None;
        }
        let mut mean = vec![0.0f32; covered.len() * nt];
        for (row, &ch) in covered.iter().enumerate() {
            for p in 0..n_pcs {
                let f = feat[ch * n_pcs + p];
                for t in 0..nt {
                    mean[row * nt + t] += f * wpca[p * nt + t];
                }
            }
        }
        let std = vec![0.0f32; mean.len()];
        Some(WaveformTemplate::with_count(covered, nt, count, mean, std))
    }
}
