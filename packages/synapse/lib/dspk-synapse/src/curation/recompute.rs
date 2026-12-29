//! A unit's numbers after an edit changed its spikes: rate, ISI violations, presence and amplitude
//! cutoff computed again as the sorters compute them ([`SortedUnit::from_spikes_with`]). SNR and the
//! composite score need the recording's noise, so they become NaN (unknown).

use super::sorting::SortingData;
use crate::QualityCriteria;
use crate::types::SortedUnit;

/// Recomputes the units of `curated` whose spikes are not those they have in `base`. The others
/// (also a unit given back whole by an unmerge) keep the numbers the sorter stored.
pub(super) fn recompute_changed(base: &SortingData, curated: &mut SortingData) {
    // Units made by an edit have no stored numbers of their own
    let mut changed: Vec<bool> = (0..curated.units.len()).map(|u| u >= base.units.len()).collect();
    for (before, after) in base.unit_of.iter().zip(&curated.unit_of) {
        if before != after {
            for u in [before, after].into_iter().flatten() {
                changed[*u as usize] = true;
            }
        }
    }
    for (u, _) in changed.iter().enumerate().filter(|(_, c)| **c) {
        if curated.units[u].merged_into.is_some() {
            continue;
        }
        let now = measured(curated, u);
        let info = &mut curated.units[u].info;
        info.snr = now.snr;
        info.firing_rate_hz = now.firing_rate_hz;
        info.isi_violation_ratio = now.isi_violation_ratio;
        info.presence_ratio = now.presence_ratio;
        info.amplitude_cutoff = now.amplitude_cutoff;
        info.composite_score = now.composite_score;
    }
}

/// Unit `unit` computed from its spikes alone, without a template or a noise level. Its spikes are
/// in time order, as [`SortingData::by_unit`] lists them.
fn measured(sorting: &SortingData, unit: usize) -> SortedUnit {
    let spikes = &sorting.by_unit[unit];
    // Counted from where the sorting starts, as the sorter saw them
    let times = spikes.iter().map(|&k| sorting.times[k as usize].saturating_sub(sorting.start_sample)).collect();
    let mut amplitudes: Vec<f32> = spikes.iter().filter_map(|&k| sorting.amplitudes.get(k as usize).copied()).collect();
    // A spike without an amplitude (NaN): the cutoff is unknown
    if amplitudes.iter().any(|a| !a.is_finite()) {
        amplitudes.clear();
    }
    let info = &sorting.units[unit].info;
    SortedUnit::from_spikes_with(
        info.unit_id,
        Some(info.primary_channel),
        times,
        amplitudes,
        Vec::new(),
        None,
        sorting.sample_rate,
        sorting.total_samples,
        None,
        QualityCriteria::default(),
    )
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use neuro_io::zarr::sorting_zarr::SortingZarrUnit;

    use super::*;
    use crate::curation::{CurationOp, apply};
    use crate::io::sorting::sorting_zarr::from_sorting_output;
    use crate::types::SortingOutput;

    const FS: f64 = 30_000.0;
    /// 300 s.
    const TOTAL: u64 = 9_000_000;

    fn unit(id: usize, times: Vec<u64>, amplitudes: Vec<f32>) -> SortedUnit {
        let criteria = QualityCriteria::default();
        SortedUnit::from_spikes_with(id, Some(0), times, amplitudes, Vec::new(), None, FS, TOTAL, None, criteria)
    }

    /// Units 5 (700 spikes, the first half of the recording), 6 (900 spikes, some 1 ms apart) and
    /// 7 (600 spikes), as a sorter stores them, with an SNR and a score.
    fn sorting() -> SortingData {
        let amplitudes = |n: u64, from: f32| (0..n).map(|k| from + (k * 13 % 50) as f32 * 0.5).collect::<Vec<f32>>();
        let mut units = vec![
            unit(5, (0..700).map(|k| k * 6_000 + k * 7_919 % 5_000).collect(), amplitudes(700, 20.0)),
            unit(6, (0..900).map(|k| k / 2 * 19_000 + k % 2 * 30).collect(), amplitudes(900, 30.0)),
            unit(7, (0..600).map(|k| k * 14_000 + 77).collect(), amplitudes(600, 40.0)),
        ];
        for u in &mut units {
            (u.snr, u.composite_score) = (8.0, 0.7);
        }
        let output = SortingOutput::new("test", FS, TOTAL, None, units, None);
        SortingData::from_store(Path::new("/x.sorting.zarr"), from_sorting_output(&output))
    }

    fn info(s: &SortingData, id: i32) -> &SortingZarrUnit {
        &s.units[s.by_id[&id]].info
    }

    /// The unit's four numbers of its spike train are those of `expected`.
    fn assert_same(found: &SortingZarrUnit, expected: &SortedUnit) {
        for (name, a, b) in [
            ("rate", found.firing_rate_hz, expected.firing_rate_hz),
            ("isi", found.isi_violation_ratio, expected.isi_violation_ratio),
            ("presence", found.presence_ratio, expected.presence_ratio),
            ("cutoff", found.amplitude_cutoff, expected.amplitude_cutoff),
        ] {
            assert!(a == b || (a.is_nan() && b.is_nan()), "{name}: {a}, expected {b}");
        }
        assert_eq!(found.num_spikes, expected.num_spikes());
    }

    /// The spikes of `s` that `keep` takes (unit id, time), as one unit computed directly.
    fn direct(s: &SortingData, keep: impl Fn(usize, u64) -> bool) -> SortedUnit {
        let kept = (0..s.times.len()).filter(|&k| {
            let u = s.unit_of[k].expect("every spike has a unit") as usize;
            keep(s.units[u].info.unit_id, s.times[k])
        });
        let (times, amplitudes) = kept.map(|k| (s.times[k], s.amplitudes[k])).unzip();
        unit(0, times, amplitudes)
    }

    #[test]
    fn recomputed_numbers_equal_the_stored_ones() {
        let mut s = sorting();
        assert!(info(&s, 5).amplitude_cutoff.is_finite() && info(&s, 6).isi_violation_ratio > 0.0);
        for u in 0..s.units.len() {
            assert_same(&s.units[u].info, &measured(&s, u));
        }
        // A sorting of a part of the recording: its times count from the recording's start
        s.start_sample = 1_234_567;
        s.times.iter_mut().for_each(|t| *t += 1_234_567);
        for u in 0..s.units.len() {
            assert_same(&s.units[u].info, &measured(&s, u));
        }
    }

    #[test]
    fn a_merge_has_the_numbers_of_all_its_spikes() {
        let base = sorting();
        let s = apply(&base, &[CurationOp::Merge { units: vec![5, 6], into: 8 }]);
        let merged = info(&s, 8);
        assert_same(merged, &direct(&base, |id, _| id == 5 || id == 6));
        assert!((merged.firing_rate_hz - 1_600.0 / 300.0).abs() < 1e-9, "{}", merged.firing_rate_hz);
        assert!(merged.snr.is_nan() && merged.composite_score.is_nan(), "unknown without the noise");
        assert_eq!(info(&s, 7), info(&base, 7), "a unit not merged");
    }

    #[test]
    fn a_merge_with_missing_amplitudes_has_no_cutoff() {
        let mut base = sorting();
        let first = base.by_unit[0][0] as usize;
        base.amplitudes[first] = f32::NAN;
        let s = apply(&base, &[CurationOp::Merge { units: vec![5, 6], into: 8 }]);
        assert!(info(&s, 8).amplitude_cutoff.is_nan() && info(&s, 8).firing_rate_hz > 0.0);
    }

    #[test]
    fn a_split_changes_both_halves() {
        let base = sorting();
        let spikes: Vec<u64> = base.unit_times(1).into_iter().filter(|&t| t < 2_000_000).collect();
        let s = apply(&base, &[CurationOp::Split { unit: 6, spikes, into: 8 }]);
        assert_same(info(&s, 8), &direct(&base, |id, t| id == 6 && t < 2_000_000));
        assert_same(info(&s, 6), &direct(&base, |id, t| id == 6 && t >= 2_000_000));
        for id in [6, 8] {
            assert!(info(&s, id).snr.is_nan() && info(&s, id).composite_score.is_nan(), "unit {id}");
        }
        assert_eq!(info(&s, 5), info(&base, 5));
    }

    #[test]
    fn an_unmerge_restores_the_numbers_of_whole_units() {
        let base = sorting();
        let merge = CurationOp::Merge { units: vec![5, 6], into: 8 };
        let s = apply(&base, &[merge.clone(), CurationOp::Unmerge { unit: 8 }]);
        for id in [5, 6, 7] {
            assert_eq!(info(&s, id), info(&base, id), "unit {id}");
        }
        // A spike of unit 5 split off meanwhile: 5 is computed again, 6 is whole
        let gone = base.unit_times(0)[3];
        let split = CurationOp::Split { unit: 8, spikes: vec![gone], into: 9 };
        let s = apply(&base, &[merge, split, CurationOp::Unmerge { unit: 8 }]);
        assert_same(info(&s, 5), &direct(&base, |id, t| id == 5 && t != gone));
        assert!(info(&s, 5).snr.is_nan() && info(&s, 5).composite_score.is_nan());
        assert_eq!(info(&s, 6), info(&base, 6));
    }

    #[test]
    fn a_label_changes_only_the_label() {
        let base = sorting();
        let s = apply(&base, &[CurationOp::Label { units: vec![5], label: "noise".into() }]);
        let expected = SortingZarrUnit { quality_label: "noise".into(), ..info(&base, 5).clone() };
        assert_eq!(info(&s, 5), &expected);
        assert!([6, 7].iter().all(|&id| info(&s, id) == info(&base, id)));
    }
}
