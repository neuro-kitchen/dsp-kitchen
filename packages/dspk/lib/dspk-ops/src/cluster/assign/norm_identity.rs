//! The norm identity: `‖x − c‖² = ‖x‖² + ‖c‖² − 2 x·c`, the dots of a block of points with every
//! centre from one matmul, then the argmin pass. Same labels as [`super::original`] up to
//! near-ties (`kmeans::tests::norm_identity_assignment_matches_the_direct_one`,
//! `emeans::tests::norm_identity_batches_give_the_direct_run`).

use crate::base::compute::LaunchGeometry;
use crate::cluster::points::DevicePoints;
use crate::core::buffer;
use cubecl::prelude::*;
use cubecl::server::Handle;

/// Whether k-means' assignment was faster this way on both cuda and wgpu (`bench_cluster::
/// kmeans_assignment`, 200000 points): `d ≥ 48`, or `d ≥ 32` with `k ≥ 128` (3–13× at `d = 64`).
pub(crate) fn prefers_kmeans(d: usize, k: usize) -> bool {
    d >= 48 || (d >= 32 && k >= 128)
}

/// Whether e-means was faster this way on both cuda and wgpu (`bench_cluster::emeans_assignment`,
/// 200000 points): `d ≥ 32` with `k ≥ 128` (its mini-batches are smaller than k-means' passes, so
/// fewer centres do not pay).
pub(crate) fn prefers_emeans(d: usize, k: usize) -> bool {
    d >= 32 && k >= 128
}

/// Bytes of dots a [`nearest`] block may hold.
const DOTS_BLOCK_BYTES: usize = 64 << 20;

/// The nearest of the `k` `centres` (`[k, d]` on the device) for the points `range`, by
/// `‖x‖² + ‖c‖² − 2 x·c` with one matmul per block: `label[i]` and `dist[i]` (clamped at 0) for `i`
/// in `range` (both buffers hold `n`).
pub(crate) fn nearest(
    client: &Client,
    points: &DevicePoints,
    centres: &Handle,
    k: usize,
    range: std::ops::Range<usize>,
    label: &Handle,
    dist: &Handle,
) {
    use crate::cluster::kernels::points::{centre_sq_norms_kernel, nearest_from_dots_kernel, point_sq_norms_kernel};
    use crate::linalg::{MatrixView, matmul};
    let (n, d) = (points.n, points.d);
    if range.is_empty() || k == 0 {
        return;
    }
    let c_norms = buffer::empty::<f32>(client, k);
    let geom = LaunchGeometry::elementwise(client, k);
    // SAFETY: `centres` holds `k · d`, `c_norms` `k`
    unsafe {
        centre_sq_norms_kernel::launch::<f32>(
            client,
            geom.cube_count,
            geom.cube_dim,
            BufferArg::from_raw_parts(centres.clone(), k * d),
            BufferArg::from_raw_parts(c_norms.clone(), k),
            k as u32,
            d as u32,
        );
    }
    // Cᵀ `[d, k]`; a block of points as rows `[rows, d]` (feature-major: column-major rows)
    let ct = MatrixView::row_major(centres, k * d, k, d).transposed();
    let block = ((DOTS_BLOCK_BYTES / 4 / k).max(64) / 64 * 64).min(range.len().div_ceil(64) * 64);
    let dots = buffer::empty::<f32>(client, block * k);
    let x_norms = buffer::empty::<f32>(client, block);
    for r0 in range.clone().step_by(block) {
        let rows = block.min(range.end - r0);
        let geom = LaunchGeometry::elementwise(client, rows);
        // SAFETY: `points` holds `d · n` and `r0 + rows ≤ n`; `x_norms` holds `block ≥ rows`
        unsafe {
            point_sq_norms_kernel::launch::<f32>(
                client,
                geom.cube_count.clone(),
                geom.cube_dim,
                BufferArg::from_raw_parts(points.handle.clone(), d * n),
                BufferArg::from_raw_parts(x_norms.clone(), block),
                n as u32,
                d as u32,
                r0 as u32,
                rows as u32,
            );
        }
        let x = MatrixView::strided(&points.handle, d * n, r0, [1, rows, d], [rows * d, 1, n]);
        matmul::<f32>(client, &x, &ct, &dots, block * k);
        // SAFETY: `dots` holds `block · k`, the norms `block` and `k`; `label` and `dist` `n`
        unsafe {
            nearest_from_dots_kernel::launch::<f32>(
                client,
                geom.cube_count,
                geom.cube_dim,
                BufferArg::from_raw_parts(dots.clone(), block * k),
                BufferArg::from_raw_parts(x_norms.clone(), block),
                BufferArg::from_raw_parts(c_norms.clone(), k),
                BufferArg::from_raw_parts(label.clone(), n),
                BufferArg::from_raw_parts(dist.clone(), n),
                r0 as u32,
                rows as u32,
                k as u32,
            );
        }
    }
}
