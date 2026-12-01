//! Template similarity and merge suggestions on `WaveformTemplate`s: dspk-ops' L1 template
//! similarity ([`dspk_ops::linalg::similarity`]: SpikeInterface's `template_similarity`, method l1,
//! support union), the one every sorter and curation use.

use dspk_ops::linalg::{l1_similarity, pairs_above, similarity_matrix};

use crate::metrics::WaveformTemplate;

/// The similarity in `[0, 1]` of two templates and the shift of `b` that gives it, within
/// `±num_shifts` samples (at most `(len − 1) / 2` of the shorter template): over the channels
/// either template has (a channel one lacks counts as 0); 0 when they share no channel.
pub fn template_similarity(a: &WaveformTemplate, b: &WaveformTemplate, num_shifts: usize) -> (f32, isize) {
    let len = a.num_samples.min(b.num_samples);
    if len == 0 || !a.channel_ids.iter().any(|c| b.channel_row(*c).is_some()) {
        return (0.0, 0);
    }
    let mut channels: Vec<usize> = a.channel_ids.iter().chain(&b.channel_ids).copied().collect();
    channels.sort_unstable();
    channels.dedup();
    let va = |s: usize, c: usize| a.channel_row(c).map_or(0.0, |r| r[s]);
    let vb = |s: usize, c: usize| b.channel_row(c).map_or(0.0, |r| r[s]);
    let (sim, lag) = l1_similarity(&channels, len, num_shifts.min((len - 1) / 2), &va, &vb);
    (sim as f32, lag as isize)
}

/// The symmetric `[U, U]` matrix of [`template_similarity`] across all unit templates.
pub fn compute_template_similarity_matrix(templates: &[WaveformTemplate], num_shifts: usize) -> Vec<f32> {
    similarity_matrix(templates.len(), |i, j| template_similarity(&templates[i], &templates[j], num_shifts).0)
}

/// Pairs of unit indices `(unit_i, unit_j, similarity)` whose template similarity is at least
/// `merge_threshold` (e.g. `0.90`).
pub fn suggest_template_merges(
    templates: &[WaveformTemplate],
    num_shifts: usize,
    merge_threshold: f32,
) -> Vec<(usize, usize, f32)> {
    let mat = compute_template_similarity_matrix(templates, num_shifts);
    pairs_above(&mat, templates.len(), merge_threshold)
}
