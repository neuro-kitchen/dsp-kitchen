//! Similarity of multi-channel templates: SpikeInterface's `template_similarity` with method
//! `l1` and support `union` (`postprocessing/template_similarity.py`, MIT; the reference of dspk,
//! ported with SpyKING CIRCUS 2): `1 − Σ|a − b| / (Σ|a| + Σ|b|)` over the channels either template
//! has, `b` shifted against the window `[n, width − n)` of `a`, at the best of `±n` shifts. Also a
//! symmetric matrix of a pairwise similarity, and the pairs above a threshold.
//!
//! Templates are read through accessors `value(sample, channel)`, so every layout uses the same
//! arithmetic in the same order (samples outer, channels inner): time-major arrays, rows per
//! channel, a channel a template does not have (0).

/// The L1 distance `Σ|a − b| / (Σ|a| + Σ|b|)` of `a` on samples `[n, width − n)` and `b` shifted by
/// `shift` (`−n ≤ shift ≤ n`), over `channels`.
pub fn l1_distance(
    channels: &[usize],
    width: usize,
    num_shifts: usize,
    shift: i64,
    a: &impl Fn(usize, usize) -> f32,
    b: &impl Fn(usize, usize) -> f32,
) -> f64 {
    let span = width - 2 * num_shifts;
    let (mut diff, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for s in 0..span {
        let (sa, sb) = (s + num_shifts, (s as i64 + num_shifts as i64 + shift) as usize);
        for &c in channels {
            let (x, y) = (a(sa, c) as f64, b(sb, c) as f64);
            diff += (x - y).abs();
            na += x.abs();
            nb += y.abs();
        }
    }
    diff / (na + nb)
}

/// The similarity `1 − distance` at the shift of smallest [`l1_distance`] among `−n..=n` (the first
/// of equal distances), and that shift.
pub fn l1_similarity(
    channels: &[usize],
    width: usize,
    num_shifts: usize,
    a: &impl Fn(usize, usize) -> f32,
    b: &impl Fn(usize, usize) -> f32,
) -> (f64, i64) {
    let n = num_shifts as i64;
    let (mut best, mut lag) = (f64::INFINITY, 0i64);
    for shift in -n..=n {
        let d = l1_distance(channels, width, num_shifts, shift, a, b);
        if d < best {
            best = d;
            lag = shift;
        }
    }
    (1.0 - best, lag)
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
        let wave = |c: f32| move |s: usize, _ch: usize| (-((s as f32 - c) / 2.0).powi(2)).exp();
        let (a, b) = (wave(20.0), wave(22.0));
        let (sim, lag) = l1_similarity(&[0], 40, 4, &a, &b);
        assert!(sim > 0.99, "{sim}");
        assert_eq!(lag, 2);
        let mat = similarity_matrix(3, |i, j| if (i, j) == (0, 2) { 0.95 } else { 0.1 });
        assert_eq!(pairs_above(&mat, 3, 0.9), vec![(0, 2, 0.95)]);
    }
}
