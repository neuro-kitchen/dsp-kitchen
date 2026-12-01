//! Gaussian-process (kriging) interpolation between sensor positions: the weights
//! $W = K_{\text{target}, \text{source}} (K_{\text{source}, \text{source}} + \lambda I)^{-1}$ that
//! map signals at `source` positions to `target` positions (a Gaussian kernel of width σ). Drift
//! correction of probe recordings (dspk-synapse) and interpolation onto any grid use them; the
//! run kernel ([`super::kernels::kriging`]) applies a few weight sets along a chunk.

use crate::base::{DspError, DspResult};
use crate::linalg::cholesky_solve;

/// Computes the $[M \times K]$ spatial Kriging weight matrix mapping observed channels
/// at `source_xy` to drift-shifted target positions `target_xy`. Fails when the regularized kernel
/// matrix is not positive definite (e.g. non-finite positions).
///
/// # Errors
///
/// When the regularized kernel matrix is not positive definite (e.g. non-finite positions).
pub fn compute_kriging_weight_matrix(
    source_xy: &[[f32; 2]],
    target_xy: &[[f32; 2]],
    sigma_um: f32,
    regularization: f32,
) -> DspResult<Vec<f32>> {
    let k = source_xy.len();
    let m = target_xy.len();
    if k == 0 || m == 0 {
        return Ok(Vec::new());
    }

    let two_sigma_sq = (2.0 * (sigma_um as f64) * (sigma_um as f64)).max(MIN_TWO_SIGMA_SQ_UM2);
    let reg = regularization.max(MIN_REGULARIZATION) as f64;

    let mut k_ss = vec![0.0f64; k * k];
    for i in 0..k {
        for j in 0..k {
            let dx = (source_xy[i][0] - source_xy[j][0]) as f64;
            let dy = (source_xy[i][1] - source_xy[j][1]) as f64;
            let mut val = (-(dx * dx + dy * dy) / two_sigma_sq).exp();
            if i == j {
                val += reg;
            }
            k_ss[i * k + j] = val;
        }
    }

    // Right-hand side: K_source_target of shape [k, m]
    let mut k_st = vec![0.0f64; k * m];
    for i in 0..k {
        for j in 0..m {
            let dx = (source_xy[i][0] - target_xy[j][0]) as f64;
            let dy = (source_xy[i][1] - target_xy[j][1]) as f64;
            k_st[i * m + j] = (-(dx * dx + dy * dy) / two_sigma_sq).exp();
        }
    }

    // Solve K_ss * W^T = K_st -> W^T is [k, m], transpose to W of shape [m, k]
    let wt = cholesky_solve(&k_ss, &k_st, k, m).ok_or_else(|| {
        DspError::InvalidConfig(format!(
            "kriging kernel of {k} sites is not positive definite (non-finite site positions?)"
        ))
    })?;
    let mut w = vec![0.0f32; m * k];
    for r in 0..m {
        for c in 0..k {
            w[r * k + c] = wt[c * m + r] as f32;
        }
    }
    Ok(w)
}

/// Smallest `2σ²` (µm²) of the Gaussian kernel (σ below ~0.7 µm would make it singular-prone).
const MIN_TWO_SIGMA_SQ_UM2: f64 = 1.0;
/// Smallest ridge added to the kernel diagonal.
const MIN_REGULARIZATION: f32 = 1e-5;

/// Ridge `λ` added to the kernel diagonal by the drift corrections (relative to the unit kernel
/// peak): keeps the solve stable when sites nearly coincide.
pub const KRIGING_REGULARIZATION: f32 = 1e-2;
