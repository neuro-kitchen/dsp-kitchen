//! Similarity of multi-row signals: the cosine similarity at the best lag of rows paired one to
//! one (template merging in spike sorting, matching waveforms of any kind), a symmetric matrix of a
//! pairwise similarity, and the pairs above a threshold.

use crate::math::{cross_correlation, peak_lag};

/// The cosine similarity in `[-1, 1]` at the best lag within `±max_lag` (at most `len / 2`) of
/// paired rows, and that lag: the cross-correlations of every pair (first `len` samples of each
/// row) summed, over `norm_a · norm_b` (the norms of the whole signals, so a row present in only
/// one of them lowers the similarity). `(0, 0)` without pairs.
pub fn lagged_cosine(pairs: &[(&[f32], &[f32])], len: usize, norm_a: f32, norm_b: f32, max_lag: usize) -> (f32, isize) {
    if pairs.is_empty() || len == 0 {
        return (0.0, 0);
    }
    let denom = norm_a.max(1e-8) * norm_b.max(1e-8);
    let max_lag = max_lag.min(len / 2);
    let mut corr = vec![0.0f32; 2 * max_lag + 1];
    for (ra, rb) in pairs {
        for (c, v) in corr.iter_mut().zip(cross_correlation(&ra[..len], &rb[..len], max_lag)) {
            *c += v;
        }
    }
    match peak_lag(&corr, max_lag) {
        Some(p) => ((p.value / denom).clamp(-1.0, 1.0), p.lag),
        None => (0.0, 0),
    }
}

/// The symmetric `[n, n]` matrix of `similarity(i, j)` (computed for `i < j`), 1 on the diagonal.
pub fn similarity_matrix(n: usize, similarity: impl Fn(usize, usize) -> f32) -> Vec<f32> {
    let mut mat = vec![0.0f32; n * n];
    for i in 0..n {
        mat[i * n + i] = 1.0;
        for j in (i + 1)..n {
            let s = similarity(i, j);
            mat[i * n + j] = s;
            mat[j * n + i] = s;
        }
    }
    mat
}

/// The pairs `(i, j, similarity)`, `i < j`, of an `[n, n]` matrix at or above `threshold`.
pub fn pairs_above(mat: &[f32], n: usize, threshold: f32) -> Vec<(usize, usize, f32)> {
    let mut pairs = Vec::new();
    for i in 0..n {
        for j in (i + 1)..n {
            if mat[i * n + j] >= threshold {
                pairs.push((i, j, mat[i * n + j]));
            }
        }
    }
    pairs
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_shifted_copy_is_found_at_its_lag() {
        let a: Vec<f32> = (0..40).map(|i| (-((i as f32 - 20.0) / 3.0).powi(2)).exp()).collect();
        let b: Vec<f32> = (0..40).map(|i| (-((i as f32 - 23.0) / 3.0).powi(2)).exp()).collect();
        let norm = |x: &[f32]| x.iter().map(|v| v * v).sum::<f32>().sqrt();
        let (s, lag) = lagged_cosine(&[(&a, &b)], 40, norm(&a), norm(&b), 5);
        assert!(s > 0.99, "{s}");
        assert_eq!(lag.abs(), 3);
        let mat = similarity_matrix(3, |i, j| if (i, j) == (0, 2) { 0.95 } else { 0.1 });
        assert_eq!(pairs_above(&mat, 3, 0.9), vec![(0, 2, 0.95)]);
    }
}
