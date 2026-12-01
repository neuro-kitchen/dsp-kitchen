//! Lag-maximized template cosine similarity and merge suggestions: dspk-ops' similarity
//! ([`dspk_ops::linalg::similarity`]) on `WaveformTemplate`s, rows paired by recording channel.

use dspk_ops::linalg::{lagged_cosine, pairs_above, similarity_matrix};

use crate::metrics::WaveformTemplate;

/// Computes the lag-maximized cosine similarity in `[-1.0, 1.0]` and best sample shift
/// between two multi-channel `WaveformTemplate`s. Rows are paired by recording channel; channels
/// covered by only one template contribute to its norm but not to the dot product.
pub fn template_max_cosine_similarity(
    a: &WaveformTemplate,
    b: &WaveformTemplate,
    max_lag_samples: usize,
) -> (f32, isize) {
    let len = a.num_samples.min(b.num_samples);
    let pairs: Vec<(&[f32], &[f32])> =
        a.channel_ids.iter().enumerate().filter_map(|(r, &c)| b.channel_row(c).map(|rb| (a.row(r), rb))).collect();
    let norm = |t: &WaveformTemplate| t.mean.iter().map(|v| v * v).sum::<f32>().sqrt();
    lagged_cosine(&pairs, len, norm(a), norm(b), max_lag_samples)
}

/// Computes the symmetric `[U, U]` lag-maximized cosine similarity matrix across all unit templates.
pub fn compute_template_similarity_matrix(templates: &[WaveformTemplate], max_lag_samples: usize) -> Vec<f32> {
    similarity_matrix(templates.len(), |i, j| {
        template_max_cosine_similarity(&templates[i], &templates[j], max_lag_samples).0
    })
}

/// Suggests pairs of unit indices `(unit_i, unit_j, similarity)` whose template similarity
/// exceeds `merge_threshold` (e.g. `0.90`).
pub fn suggest_template_merges(
    templates: &[WaveformTemplate],
    max_lag_samples: usize,
    merge_threshold: f32,
) -> Vec<(usize, usize, f32)> {
    let mat = compute_template_similarity_matrix(templates, max_lag_samples);
    pairs_above(&mat, templates.len(), merge_threshold)
}
