//! Truncated SVD of a host matrix as scikit-learn's `TruncatedSVD` gives it: the rows projected on
//! the leading right singular vectors, with no centring.

use super::symmetric_eigen_cpu;

/// Projections of the rows of `x` (`[n, d]`) on its `k` leading right singular vectors (uncentred,
/// as `TruncatedSVD`): `x · V`, `[n, k]`.
pub fn truncated_svd(x: &[f32], n: usize, d: usize, k: usize) -> Vec<f32> {
    let mut g = vec![0.0f64; d * d];
    for row in x.chunks_exact(d) {
        for a in 0..d {
            let ra = row[a] as f64;
            for b in a..d {
                g[a * d + b] += ra * row[b] as f64;
            }
        }
    }
    for a in 0..d {
        for b in 0..a {
            g[a * d + b] = g[b * d + a];
        }
    }
    let eig = symmetric_eigen_cpu(&g, d);
    let k = k.min(d);
    let mut out = Vec::with_capacity(n * k);
    for row in x.chunks_exact(d) {
        for c in 0..k {
            out.push((0..d).map(|a| row[a] as f64 * eig.vectors[a * d + c]).sum::<f64>() as f32);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn truncated_svd_recovers_a_rank_one_direction() {
        let d = 4;
        let x: Vec<f32> = (0..50)
            .flat_map(|i| {
                let t = i as f32 - 25.0;
                [t, 2.0 * t, 0.0, -t]
            })
            .collect();
        let p = truncated_svd(&x, 50, d, 1);
        let norm = (1.0f32 + 4.0 + 1.0).sqrt();
        for i in 0..50 {
            let t = i as f32 - 25.0;
            assert!((p[i].abs() - (t * norm).abs()).abs() < 1e-3, "{} vs {}", p[i], t * norm);
        }
    }
}
