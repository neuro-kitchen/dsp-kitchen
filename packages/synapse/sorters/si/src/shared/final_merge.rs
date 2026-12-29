//! The final merges of a run ([`auto_merge`]) on its matched spikes.

use dspk_synapse::clustering::{AutoMergeOptions, auto_merge};
use dspk_synapse::templates::Templates;

use super::window_matching::MatchedSpikes;

/// The units after their final merges.
#[derive(Debug, Clone)]
pub struct FinalUnits {
    /// Ordered by sample, then unit.
    pub spikes: MatchedSpikes,
    pub templates: Templates,
    pub merges: usize,
}

/// Merges the units of `spikes` (`0..templates.len()`); `total`: the recording's samples.
pub fn merge_units(
    spikes: &MatchedSpikes,
    templates: Templates,
    positions: &[[f32; 2]],
    fs: f64,
    total: u64,
    options: &AutoMergeOptions,
) -> FinalUnits {
    let mut order: Vec<usize> = (0..spikes.samples.len()).collect();
    order.sort_by_key(|&i| (spikes.samples[i], spikes.units[i]));
    let samples: Vec<u64> = order.iter().map(|&i| spikes.samples[i]).collect();
    let mut units: Vec<Vec<usize>> = vec![Vec::new(); templates.len()];
    for (i, &o) in order.iter().enumerate() {
        units[spikes.units[o] as usize].push(i);
    }
    let merged = auto_merge(&samples, units, templates, positions, fs, total, options);
    let mut kept: Vec<(u64, u32, f32)> = Vec::new();
    for (u, list) in merged.spikes.iter().enumerate() {
        kept.extend(list.iter().map(|&i| (samples[i], u as u32, spikes.scalings[order[i]])));
    }
    kept.sort_by_key(|s| (s.0, s.1));
    let mut spikes = MatchedSpikes::default();
    kept.into_iter().for_each(|s| spikes.push(s));
    FinalUnits { spikes, templates: merged.templates, merges: merged.merges }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Units too small to merge keep their spikes, each with its own amplitude, in time order.
    #[test]
    fn unmerged_units_keep_their_spikes_in_time_order() {
        let spikes = MatchedSpikes { samples: vec![30, 10, 20], units: vec![1, 0, 1], scalings: vec![0.3, 0.1, 0.2] };
        let templates = Templates {
            unit_ids: vec![4, 7],
            width: 2,
            channels: 2,
            data: vec![-1.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 1.0],
            sparsity: vec![true, false, false, true],
        };
        let positions = [[0.0, 0.0], [0.0, 200.0]];
        let options = AutoMergeOptions { num_shifts: 0, ..Default::default() };
        let out = merge_units(&spikes, templates.clone(), &positions, 1000.0, 100, &options);
        assert_eq!((out.merges, &out.templates), (0, &templates));
        let want = MatchedSpikes { samples: vec![10, 20, 30], units: vec![0, 1, 1], scalings: vec![0.1, 0.2, 0.3] };
        assert_eq!(out.spikes, want);
    }
}
