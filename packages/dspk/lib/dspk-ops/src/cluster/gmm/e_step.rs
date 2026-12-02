//! The original E-step: one unit per spike, `(x − μ_c)ᵀ P_c (x − μ_c)` element by element for
//! every component ([`gmm_e_step_kernel`]).

use crate::base::compute::LaunchGeometry;
use crate::core::buffer;
use cubecl::prelude::*;

use super::EStepBuffers;
use crate::cluster::kernels::gmm_e_step_kernel;

/// Responsibilities, log-likelihoods and Mahalanobis distances of every spike into `bufs`, from
/// the components' `means` (`[k, d]`), `precisions` (`[k, d, d]`) and `log_norms`
/// (`ln π_c − ½ (d ln 2π + ln |Σ_c|)`, `[k]`).
pub(super) fn run(client: &Client, bufs: &EStepBuffers, means: &[f32], precisions: &[f32], log_norms: &[f32]) {
    let EStepBuffers { n, d, k, .. } = *bufs;
    let geom = LaunchGeometry::elementwise(client, n);
    // SAFETY: every array is passed with the length it was created with
    unsafe {
        gmm_e_step_kernel::launch::<f32>(
            client,
            geom.cube_count,
            geom.cube_dim,
            BufferArg::from_raw_parts(bufs.features.clone(), n * d),
            BufferArg::from_raw_parts(buffer::upload(client, means), k * d),
            BufferArg::from_raw_parts(buffer::upload(client, precisions), k * d * d),
            BufferArg::from_raw_parts(buffer::upload(client, log_norms), k),
            BufferArg::from_raw_parts(bufs.resp.clone(), n * k),
            BufferArg::from_raw_parts(bufs.log_lik.clone(), n),
            BufferArg::from_raw_parts(bufs.mahal.clone(), n),
            n as u32,
            d as u32,
            k as u32,
        );
    }
}
