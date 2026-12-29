//! One channel's units, as the Sorting screen shows them: each unit's waveform (mean and standard
//! deviation) and the channel's spikes on their first two principal components. The same function
//! runs in the app and on a server for a page it serves, which then receives these few numbers
//! instead of the recording's windows.

use serde::{Deserialize, Serialize};

use dspk_synapse::curation::CurationOp;
use dspk_synapse::curation::sorting::SortingData;
use dspk_synapse::curation::waveforms::{Snippets, Windows};

/// The most units, and spikes of each, one call reads (a caller may ask for more: it gets these).
pub const MAX_UNITS: usize = 64;
pub const MAX_SPIKES_PER_UNIT: usize = 2000;

/// What is asked: units by index, read on one channel of the recording.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChannelRequest {
    pub units: Vec<usize>,
    pub channel: usize,
    pub spikes_per_unit: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChannelCall {
    /// The `.sorting.zarr`, under the data root.
    pub path: String,
    /// The page's curation edits, saved or not (units numbered as on the page).
    pub ops: Vec<CurationOp>,
    pub request: ChannelRequest,
    /// As [`super::service::ViewsCall::processing`].
    #[serde(default)]
    pub processing: Vec<String>,
}

/// A unit's waveform on the channel; empty when no spike of it was read.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct UnitWave {
    pub unit: usize,
    pub mean: Vec<f32>,
    pub sd: Vec<f32>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ChannelUnits {
    /// One per unit asked for, in that order.
    pub waves: Vec<UnitWave>,
    /// The spikes on PC1 and PC2, and the unit of each (`None`: unsorted).
    pub points: Vec<[f32; 2]>,
    pub labels: Vec<Option<u32>>,
}

/// Reads the spikes of `request` from `windows`; units the sorting does not have are left out.
pub fn channel_units(sorting: &SortingData, windows: &Windows, request: &ChannelRequest) -> ChannelUnits {
    let mut units = request.units.clone();
    units.retain(|&u| u < sorting.units.len());
    units.truncate(MAX_UNITS);
    let per_unit = request.spikes_per_unit.min(MAX_SPIKES_PER_UNIT);
    let snippets = Snippets::read(sorting, windows, &units, request.channel, per_unit);
    let waves = units.iter().map(|&unit| wave(unit, &snippets)).collect();
    let points = snippets.pca2();
    let labels = snippets.rows.iter().map(|(u, _, _)| *u).collect();
    ChannelUnits { waves, points, labels }
}

fn wave(unit: usize, snippets: &Snippets) -> UnitWave {
    let rows = || snippets.rows.iter().filter(|(u, _, _)| *u == Some(unit as u32)).map(|(_, _, r)| r);
    let k = rows().count() as f32;
    if k == 0.0 {
        return UnitWave { unit, ..UnitWave::default() };
    }
    let n = (snippets.before + snippets.after) as usize;
    let mean: Vec<f32> = (0..n).map(|i| rows().map(|r| r[i]).sum::<f32>() / k).collect();
    let sd = (0..n).map(|i| (rows().map(|r| (r[i] - mean[i]).powi(2)).sum::<f32>() / k).sqrt()).collect();
    UnitWave { unit, mean, sd }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dspk_synapse::curation::sorting::testing::sorting_of_units;

    /// Mean and sd over a unit's own spikes; a unit without any has none; one that does not exist
    /// is left out rather than panicking (the request comes from a page).
    #[test]
    fn waves_are_of_the_unit_s_own_spikes() {
        let rows = vec![(Some(0), 10, vec![1.0, 2.0]), (Some(0), 20, vec![3.0, 2.0]), (None, 30, vec![9.0, 9.0])];
        let snippets = Snippets { channel: 0, before: 1, after: 1, rows };
        assert_eq!(wave(0, &snippets), UnitWave { unit: 0, mean: vec![2.0, 2.0], sd: vec![1.0, 0.0] });
        assert!(wave(1, &snippets).mean.is_empty());

        let sorting = sorting_of_units(&[(5, 0, 6), (6, 1, 4)]);
        let source = dspk_ops::base::MemoryRecording::new("m", vec![0.5; 2 * 3000], 2, 1000.0).unwrap();
        let windows = Windows::read(&source);
        for channel in [0, 999] {
            let request = ChannelRequest { units: vec![1, 77], channel, spikes_per_unit: usize::MAX };
            let found = channel_units(&sorting, &windows, &request);
            assert_eq!(found.waves.iter().map(|w| w.unit).collect::<Vec<_>>(), vec![1]);
            assert_eq!(found.points.len(), found.labels.len());
        }
    }
}
