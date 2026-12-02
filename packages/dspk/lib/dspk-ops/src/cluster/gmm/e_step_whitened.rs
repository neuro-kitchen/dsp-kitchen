//! The whitened E-step: with `P_c = L_c L_cᵀ` (Cholesky), `(x − μ_c)ᵀ P_c (x − μ_c) =
//! ‖xᵀL_c − μ_cᵀL_c‖²`. Every component's `xᵀL_c` for a block of spikes comes from one batched
//! matmul (the block read once per component, batch stride 0), then
//! [`gmm_e_step_whitened_kernel`] takes the norms and the responsibilities. Same fit as the
//! original within rounding (`tests::whitened_e_step_gives_the_direct_fit`).

use crate::base::compute::LaunchGeometry;
use crate::core::buffer;
use crate::linalg::{MatrixView, cholesky, matmul};
use cubecl::prelude::*;

use super::EStepBuffers;
use crate::cluster::kernels::gmm::gmm_e_step_whitened_kernel;

/// Bytes of `xᵀL` one block may hold.
const BLOCK_BYTES: usize = 64 << 20;

/// Whether the whitened E-step was faster on both cuda and wgpu at this size with the same fit
/// (`bench_cluster::gmm_e_step`, 50000 spikes): `d ≥ 32` (up to 1.7×), or `d ≥ 16` with `k ≥ 16`.
pub(super) fn prefers(d: usize, k: usize) -> bool {
    d >= 32 || (d >= 16 && k >= 16)
}

/// [`super::e_step::run`] through the whitened form; `None` (nothing written) when a precision
/// has no Cholesky factor.
pub(super) fn run(
    client: &Client,
    bufs: &EStepBuffers,
    means: &[f32],
    precisions: &[f32],
    log_norms: &[f32],
) -> Option<()> {
    let EStepBuffers { n, d, k, .. } = *bufs;
    let (l, b) = whitening(means, precisions, k, d)?;
    let block = ((BLOCK_BYTES / 4 / (k * d).max(1)).max(64) / 64 * 64).min(n.div_ceil(64) * 64);
    let y = buffer::empty::<f32>(client, k * block * d);
    let (l, b, norms) = (buffer::upload(client, &l), buffer::upload(client, &b), buffer::upload(client, log_norms));
    let rhs = MatrixView::batched_row_major(&l, k * d * d, k, d, d);
    for r0 in (0..n).step_by(block) {
        let rows = block.min(n - r0);
        // Every component's batch reads the same block of features (batch stride 0)
        let x = MatrixView::strided(&bufs.features, n * d, r0 * d, [k, rows, d], [0, d, 1]);
        matmul::<f32>(client, &x, &rhs, &y, k * block * d);
        let geom = LaunchGeometry::elementwise(client, rows);
        // SAFETY: `y` holds `k · block · d`; every array its creation length
        unsafe {
            gmm_e_step_whitened_kernel::launch::<f32>(
                client,
                geom.cube_count,
                geom.cube_dim,
                BufferArg::from_raw_parts(y.clone(), k * block * d),
                BufferArg::from_raw_parts(b.clone(), k * d),
                BufferArg::from_raw_parts(norms.clone(), k),
                BufferArg::from_raw_parts(bufs.resp.clone(), n * k),
                BufferArg::from_raw_parts(bufs.log_lik.clone(), n),
                BufferArg::from_raw_parts(bufs.mahal.clone(), n),
                r0 as u32,
                rows as u32,
                d as u32,
                k as u32,
            );
        }
    }
    Some(())
}

/// Per component the lower Cholesky factor `L_c` of its precision (`P_c = L_c L_cᵀ`, `[k, d, d]`)
/// and `b_c = μ_cᵀ L_c` (`[k, d]`); `None` when a precision is not positive definite.
fn whitening(means: &[f32], precisions: &[f32], k: usize, d: usize) -> Option<(Vec<f32>, Vec<f32>)> {
    let mut l_all = Vec::with_capacity(k * d * d);
    let mut b = vec![0.0f32; k * d];
    for c in 0..k {
        let p: Vec<f64> = precisions[c * d * d..(c + 1) * d * d].iter().map(|&v| v as f64).collect();
        let l = cholesky(&p, d)?;
        for j in 0..d {
            b[c * d + j] = (0..d).map(|r| means[c * d + r] as f64 * l[r * d + j]).sum::<f64>() as f32;
        }
        l_all.extend(l.iter().map(|&v| v as f32));
    }
    Some((l_all, b))
}
