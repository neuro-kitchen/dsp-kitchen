//! SpikeInterface's `auto_merge_units` with the `x_contaminations` preset (`curation/auto_merge.py`,
//! `curation/curation_tools.py`, `core/sorting_tools.py`, `metrics/quality/misc_metrics.py`; MIT), as
//! SpyKING CIRCUS 2's `final_cleaning_circus` runs it: one pass per template-difference threshold
//! (`template_diff_thresh`), each repeated while it merges something.
//!
//! One iteration, over the pairs `i < j`:
//! 1. units with fewer than `min_spikes` spikes, or a refractory contamination (Llobet & Wyngaard
//!    2022, `1 − √(1 − n_v (T − 2 N t_c) / (N² (t_r − t_c)))`) above `contamination_thresh`, take
//!    part in no pair;
//! 2. unit locations (template peak-to-peak centre of mass over the unit's channels) at most
//!    `max_distance_um` apart;
//! 3. template difference (`1 − similarity`, [`crate::templates::lagged_similarity`]) below the threshold;
//! 4. cross-contamination test: the coincidences of the two trains within the refractory period
//!    (minus those within the censored period, both with upstream's fractional borders) against a
//!    binomial with `n = N₁ N₂ ((1 − C₁) cc_thresh + C₁)`, `p = 2 t_r / T`; pairs whose p-value
//!    exceeds `p_value` stay;
//! 5. the merge must not lower `firing rate · (1 − (1 + balance) · contamination)` of either unit
//!    (merged train censored at `censored_period_ms`).
//!
//! The pairs are joined into connected components; a group merges when its units' channels overlap
//! (intersection / union) by at least `sparsity_overlap`. A merged unit gets the next free id; its
//! spikes are the group's, every spike closer than `censor_ms` to the previous one dropped; its
//! template the spike-count-weighted average on the channels all members share; its location and
//! its similarities to every unit computed anew (full ±shifts, the new template against all).
//!
//! The binomial survival function is SciPy's `binom.sf` evaluated by `interp1d(kind="quadratic")`
//! over the integers around `n` (upstream's `binom_sf`): the regularised incomplete beta function
//! (continued fraction) and a degree-2 interpolating B-spline with SciPy's knots.

use dspk_ops::linalg::l1_similarity;
use dspk_ops::math::binomial::binom_sf_interp;
use std::collections::BTreeMap;

use crate::templates::Templates;

/// Settings of [`auto_merge`] (SpyKING CIRCUS 2's in [`Default`]).
#[derive(Debug, Clone, PartialEq)]
pub struct AutoMergeOptions {
    pub template_diff_thresholds: Vec<f64>,
    pub min_spikes: usize,
    pub contamination_thresh: f64,
    pub refractory_period_ms: f64,
    pub censored_period_ms: f64,
    pub max_distance_um: f64,
    pub cc_thresh: f64,
    pub p_value: f64,
    pub firing_contamination_balance: f64,
    pub sparsity_overlap: f64,
    pub censor_ms: f64,
    /// Template similarity lags (samples) each side.
    pub num_shifts: usize,
}

impl Default for AutoMergeOptions {
    fn default() -> Self {
        Self {
            template_diff_thresholds: (1..10).map(|i| 0.05 * i as f64).collect(),
            min_spikes: 100,
            contamination_thresh: 0.2,
            refractory_period_ms: 1.0,
            censored_period_ms: 0.3,
            max_distance_um: 50.0,
            cc_thresh: 0.1,
            p_value: 0.2,
            firing_contamination_balance: 1.5,
            sparsity_overlap: 0.5,
            censor_ms: 3.0,
            num_shifts: 3,
        }
    }
}

/// The units after merging: each unit's spike indices (into the input spikes, sorted by sample) and
/// templates (ids as upstream numbers them).
#[derive(Debug, Clone)]
pub struct AutoMerged {
    pub spikes: Vec<Vec<usize>>,
    pub templates: Templates,
    /// Merges applied (groups of the ids at the time).
    pub merges: usize,
}

/// Units' spikes (`units[u]`: indices into `samples`, sorted by sample) with their templates, merged
/// (module docs). `samples`: every spike's sample; `positions`: `(x, y)` µm per channel.
pub fn auto_merge(
    samples: &[u64],
    units: Vec<Vec<usize>>,
    templates: Templates,
    positions: &[[f32; 2]],
    fs: f64,
    total: u64,
    opts: &AutoMergeOptions,
) -> AutoMerged {
    let sim = crate::templates::lagged_similarity(&templates, opts.num_shifts).0;
    let loc = (0..templates.len()).map(|u| centre_of_mass(&templates, u, positions)).collect();
    let mut state = MergeState { samples, positions, fs, total, opts, units, templates, sim, loc };
    let mut merges = 0;
    for &thresh in &opts.template_diff_thresholds {
        loop {
            let before = state.templates.len();
            let mut groups = state.merge_groups(thresh);
            groups.retain(|g| state.channels_overlap(g));
            if groups.is_empty() {
                break;
            }
            state.apply_merges(&groups);
            merges += groups.len();
            if state.templates.len() >= before {
                break;
            }
        }
    }
    AutoMerged { spikes: state.units, templates: state.templates, merges }
}

/// The units as they are being merged, with what every pass reads (see [`auto_merge`]).
struct MergeState<'a> {
    samples: &'a [u64],
    positions: &'a [[f32; 2]],
    fs: f64,
    total: u64,
    opts: &'a AutoMergeOptions,
    units: Vec<Vec<usize>>,
    templates: Templates,
    /// `[units, units]` template similarities.
    sim: Vec<f64>,
    /// Unit locations (µm).
    loc: Vec<[f64; 2]>,
}

impl MergeState<'_> {
    /// One iteration's merge groups (unit indices; module docs, steps 1–5 and the graph).
    fn merge_groups(&self, thresh: f64) -> Vec<Vec<usize>> {
        let &Self { samples, fs, total, opts, .. } = self;
        let (units, t, sim, loc) = (&self.units, &self.templates, &self.sim, &self.loc);
        let k = t.len();
        let trains: Vec<Vec<i64>> = units.iter().map(|u| u.iter().map(|&i| samples[i] as i64).collect()).collect();
        let t_c = (opts.censored_period_ms * fs * 1e-3).round();
        let t_r = (opts.refractory_period_ms * fs * 1e-3).round();
        let cont: Vec<f64> = trains.iter().map(|tr| rp_contamination(tr, total as f64, t_c, t_r)).collect();
        let duration = total as f64 / fs;
        let mut pairs = Vec::new();
        for i in 0..k {
            if trains[i].len() < opts.min_spikes || cont[i] > opts.contamination_thresh {
                continue;
            }
            for j in i + 1..k {
                if trains[j].len() < opts.min_spikes || cont[j] > opts.contamination_thresh {
                    continue;
                }
                let d = (loc[i][0] - loc[j][0]).hypot(loc[i][1] - loc[j][1]);
                if d > opts.max_distance_um || 1.0 - sim[i * k + j] >= thresh {
                    continue;
                }
                let p = cross_contamination_p(&trains[i], &trains[j], fs, total as f64, opts, cont[i]);
                if p <= opts.p_value {
                    continue;
                }
                // Quality score of the merged train (censored at the censored period)
                let delta = (opts.censored_period_ms / 1000.0 * fs) as i64;
                let merged = non_duplicated(&trains[i], &trains[j], delta);
                let c_new = rp_contamination(&merged, total as f64, t_c, t_r);
                let (f1, f2, fnew) = (
                    trains[i].len() as f64 / duration,
                    trains[j].len() as f64 / duration,
                    merged.len() as f64 / duration,
                );
                let kk = 1.0 + opts.firing_contamination_balance;
                let (s1, s2, snew) = (f1 * (1.0 - kk * cont[i]), f2 * (1.0 - kk * cont[j]), fnew * (1.0 - kk * c_new));
                if snew < s1 || snew < s2 {
                    continue;
                }
                pairs.push((i, j));
            }
        }
        // Connected components with more than one unit, units in index order
        let mut parent: Vec<usize> = (0..k).collect();
        fn find(p: &mut [usize], mut a: usize) -> usize {
            while p[a] != a {
                p[a] = p[p[a]];
                a = p[a];
            }
            a
        }
        for &(a, b) in &pairs {
            let (ra, rb) = (find(&mut parent, a), find(&mut parent, b));
            if ra != rb {
                parent[ra.max(rb)] = ra.min(rb);
            }
        }
        let mut comps: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for u in 0..k {
            let r = find(&mut parent, u);
            comps.entry(r).or_default().push(u);
        }
        comps.into_values().filter(|g| g.len() > 1).collect()
    }

    /// Whether the units' channels overlap enough to merge (`sparsity_overlap`).
    fn channels_overlap(&self, group: &[usize]) -> bool {
        let (t, m) = (&self.templates, self.templates.channels);
        let union = (0..m).filter(|&c| group.iter().any(|&u| t.sparsity[u * m + c])).count();
        let inter = (0..m).filter(|&c| group.iter().all(|&u| t.sparsity[u * m + c])).count();
        union > 0 && inter as f64 / union as f64 >= self.opts.sparsity_overlap
    }

    /// Applies the merge groups (module docs).
    fn apply_merges(&mut self, groups: &[Vec<usize>]) {
        let (samples, positions, fs, opts) = (self.samples, self.positions, self.fs, self.opts);
        let (units, t, sim, loc) = (&self.units, &self.templates, &self.sim, &self.loc);
        let (k, w, m) = (t.len(), t.width, t.channels);
        let rpv = (fs * opts.censor_ms / 1000.0) as u64;
        let next_id = t.unit_ids.iter().copied().max().unwrap_or(-1) + 1;
        let in_group: Vec<bool> = (0..k).map(|u| groups.iter().any(|g| g.contains(&u))).collect();
        // Untouched units first (in order), then the merged ones
        let keep: Vec<usize> = (0..k).filter(|&u| !in_group[u]).collect();
        let mut new_units: Vec<Vec<usize>> = keep.iter().map(|&u| units[u].clone()).collect();
        let mut data: Vec<f32> =
            keep.iter().flat_map(|&u| t.data[u * w * m..(u + 1) * w * m].iter().copied()).collect();
        let mut sparsity: Vec<bool> =
            keep.iter().flat_map(|&u| t.sparsity[u * m..(u + 1) * m].iter().copied()).collect();
        let mut ids: Vec<i64> = keep.iter().map(|&u| t.unit_ids[u]).collect();
        for (gi, g) in groups.iter().enumerate() {
            let mut spikes: Vec<usize> = g.iter().flat_map(|&u| units[u].iter().copied()).collect();
            spikes.sort_by_key(|&i| (samples[i], i));
            let mut kept = Vec::with_capacity(spikes.len());
            for (n, &i) in spikes.iter().enumerate() {
                if n == 0 || samples[i] - samples[spikes[n - 1]] >= rpv {
                    kept.push(i);
                }
            }
            let counts: Vec<f64> = g.iter().map(|&u| units[u].len() as f64).collect();
            let total: f64 = counts.iter().sum();
            let mask: Vec<bool> = (0..m).map(|c| g.iter().all(|&u| t.sparsity[u * m + c])).collect();
            for s in 0..w {
                for c in 0..m {
                    let v: f64 = if mask[c] {
                        g.iter().zip(&counts).map(|(&u, n)| t.data[(u * w + s) * m + c] as f64 * n / total).sum()
                    } else {
                        0.0
                    };
                    data.push(v as f32);
                }
            }
            sparsity.extend_from_slice(&mask);
            ids.push(next_id + gi as i64);
            new_units.push(kept);
        }
        let old_index: Vec<Option<usize>> =
            (0..keep.len()).map(|i| Some(keep[i])).chain(groups.iter().map(|_| None)).collect();
        let n = ids.len();
        let nt = Templates { unit_ids: ids, width: w, channels: m, data, sparsity };
        // Similarities: kept pairs from before, merged rows anew against all
        let mut new_sim = vec![0.0f64; n * n];
        for a in 0..n {
            for b in 0..n {
                if let (Some(oa), Some(ob)) = (old_index[a], old_index[b]) {
                    new_sim[a * n + b] = sim[oa * k + ob];
                }
            }
        }
        for a in keep.len()..n {
            for b in 0..n {
                let s = similarity_full(&nt, a, b, opts.num_shifts);
                new_sim[a * n + b] = s;
                new_sim[b * n + a] = s;
            }
        }
        let mut new_loc: Vec<[f64; 2]> = keep.iter().map(|&u| loc[u]).collect();
        for a in keep.len()..n {
            new_loc.push(centre_of_mass(&nt, a, positions));
        }
        self.units = new_units;
        self.templates = nt;
        self.sim = new_sim;
        self.loc = new_loc;
    }
}

/// Similarity of units `a` (source) and `b` with every lag computed (an array compared with another:
/// no symmetric fill), the best of `±num_shifts`.
fn similarity_full(t: &Templates, a: usize, b: usize, num_shifts: usize) -> f64 {
    let (w, m) = (t.width, t.channels);
    let (sa, sb) = (&t.sparsity[a * m..(a + 1) * m], &t.sparsity[b * m..(b + 1) * m]);
    if !(0..m).any(|c| sa[c] && sb[c]) {
        return 0.0;
    }
    let chans: Vec<usize> = (0..m).filter(|&c| sa[c] || sb[c]).collect();
    let (ta, tb) = (&t.data[a * w * m..(a + 1) * w * m], &t.data[b * w * m..(b + 1) * w * m]);
    l1_similarity(&chans, w, num_shifts, &|s: usize, c: usize| ta[s * m + c], &|s: usize, c: usize| tb[s * m + c]).0
}

/// Peak-to-peak centre of mass of unit `u`'s template over its channels.
pub fn centre_of_mass(t: &Templates, u: usize, positions: &[[f32; 2]]) -> [f64; 2] {
    let (w, m) = (t.width, t.channels);
    let (mut sx, mut sy, mut sw) = (0.0f64, 0.0f64, 0.0f64);
    for c in (0..m).filter(|&c| t.sparsity[u * m + c]) {
        let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
        for s in 0..w {
            let v = t.data[(u * w + s) * m + c];
            lo = lo.min(v);
            hi = hi.max(v);
        }
        let ptp = (hi - lo) as f64;
        sx += ptp * positions[c][0] as f64;
        sy += ptp * positions[c][1] as f64;
        sw += ptp;
    }
    [sx / sw, sy / sw]
}

/// `get_non_duplicated_events` of two trains: the union sorted (stable), keeping an event when it is
/// more than `delta` after the previous one or from the same train as it.
fn non_duplicated(a: &[i64], b: &[i64], delta: i64) -> Vec<i64> {
    let mut all: Vec<(i64, u8)> = a.iter().map(|&s| (s, 0)).chain(b.iter().map(|&s| (s, 1))).collect();
    all.sort_by_key(|e| e.0);
    let mut out = Vec::with_capacity(all.len());
    for (n, e) in all.iter().enumerate() {
        if n == 0 || e.0 - all[n - 1].0 > delta || e.1 == all[n - 1].1 {
            out.push(e.0);
        }
    }
    out
}

/// Refractory contamination of a sorted train (module docs): [`crate::metrics::llobet_contamination`].
fn rp_contamination(train: &[i64], total: f64, t_c: f64, t_r: f64) -> f64 {
    crate::metrics::llobet_contamination(train, total, t_c, t_r)
}

/// Upstream `_get_border_probabilities`.
fn borders(max_time: f64) -> (i64, i64, f64, f64) {
    let high = max_time.ceil();
    let low = max_time.floor();
    let p_high = 0.5 * (max_time - high + 1.0).powi(2);
    let mut p_low = 0.5 * (1.0 - (max_time - low).powi(2)) + (max_time - low);
    if low == 0.0 {
        p_low -= 0.5 * (-max_time + 1.0).powi(2);
    }
    (low as i64, high as i64, p_low, p_high)
}

/// Upstream `compute_nb_coincidence`.
fn coincidences(a: &[i64], b: &[i64], max_time: f64) -> f64 {
    if max_time <= 0.0 {
        return 0.0;
    }
    let (low, high, p_low, p_high) = borders(max_time);
    let (mut n, mut n_low, mut n_high) = (0u64, 0u64, 0u64);
    let mut start = 0usize;
    for &x in a {
        let mut j = start;
        while j < b.len() {
            let diff = x - b[j];
            if diff > high {
                start += 1;
                j += 1;
                continue;
            }
            if diff < -high {
                break;
            }
            if diff.abs() == high {
                n_high += 1;
            } else if diff.abs() == low {
                n_low += 1;
            } else {
                n += 1;
            }
            j += 1;
        }
    }
    n as f64 + p_high * n_high as f64 + p_low * n_low as f64
}

/// Upstream `estimate_cross_contamination`'s p-value (`limit = cc_thresh`).
fn cross_contamination_p(a: &[i64], b: &[i64], fs: f64, total: f64, opts: &AutoMergeOptions, c1: f64) -> f64 {
    let (n1, n2) = (a.len() as f64, b.len() as f64);
    let t_c = (opts.censored_period_ms * 1e-3 * fs).round();
    let t_r = (opts.refractory_period_ms * 1e-3 * fs).round();
    let violations = coincidences(a, b, t_r) - coincidences(a, b, t_c);
    let n = n1 * n2 * ((1.0 - c1) * opts.cc_thresh + c1);
    let p = 2.0 * t_r / total;
    binom_sf_interp((violations - 1.0) as i64, n, p)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contamination_and_coincidences() {
        // A clean train: 1000 spikes every 1000 samples, no violations
        let clean: Vec<i64> = (0..1000).map(|i| i * 1000).collect();
        assert_eq!(rp_contamination(&clean, 1e6, 9.0, 30.0), 0.0);
        // Coincidences within 30 samples between two identical trains: every pair (diff 0)
        assert_eq!(coincidences(&clean, &clean, 30.0), 1000.0);
        let dup = non_duplicated(&clean, &clean.iter().map(|s| s + 5).collect::<Vec<_>>(), 9);
        assert_eq!(dup.len(), 1000, "the shifted copy is within the censored period");
    }

    /// Two halves of one unit merge; a distinct unit does not.
    #[test]
    fn halves_of_a_unit_merge() {
        let (w, m) = (30usize, 2usize);
        let wave: Vec<f32> = (0..w).map(|s| -10.0 * (-((s as f32 - 10.0) / 2.0).powi(2)).exp()).collect();
        let mut data = vec![0.0f32; 3 * w * m];
        for s in 0..w {
            data[s * m] = wave[s];
            data[w * m + s * m] = wave[s] * 1.02;
            data[2 * w * m + s * m + 1] = wave[s];
        }
        let sparsity = vec![true, false, true, false, false, true];
        let t = Templates { unit_ids: vec![0, 1, 2], width: w, channels: m, data, sparsity };
        let fs = 30_000.0;
        let total = 3_000_000u64;
        // One neuron firing every 2000 samples, its spikes split alternately; unit 2 independent
        let mut samples = Vec::new();
        let mut units = vec![Vec::new(), Vec::new(), Vec::new()];
        for i in 0..1400u64 {
            units[(i % 2) as usize].push(samples.len());
            samples.push(i * 2000 + 37);
        }
        for i in 0..1000u64 {
            units[2].push(samples.len());
            samples.push(i * 2900 + 11);
        }
        let mut order: Vec<usize> = (0..samples.len()).collect();
        order.sort_by_key(|&i| samples[i]);
        for u in units.iter_mut() {
            u.sort_by_key(|&i| samples[i]);
        }
        let pos = vec![[0.0f32, 0.0], [0.0, 30.0]];
        let out = auto_merge(&samples, units, t, &pos, fs, total, &AutoMergeOptions::default());
        assert_eq!(out.templates.len(), 2, "{:?}", out.templates.unit_ids);
        assert_eq!(out.templates.unit_ids, vec![2, 3]);
        assert_eq!(out.spikes[1].len(), 1400);
    }
}
