//! Point sets on the device for clustering ([`mod@super::hdbscan`], [`mod@super::kmeans`]): uploaded once,
//! **feature-major** (`[d, n]`, see [`super::kernels::points`]), subsets gathered on the device.

use crate::base::compute::LaunchGeometry;
use crate::core::buffer;
use cubecl::prelude::*;
use cubecl::server::Handle;

use super::kernels::points::{block_sums_kernel, gather_columns_kernel};

/// Values each unit of [`block_sums`] adds before the host adds the blocks in `f64`.
pub const SUM_BLOCK: usize = 1024;

/// `n` points of `d` features on the device, feature-major (`f32`).
#[derive(Clone)]
pub struct DevicePoints {
    pub handle: Handle,
    pub n: usize,
    pub d: usize,
}

impl DevicePoints {
    /// Uploads `x` (`[n, d]` row-major, as callers hold points), transposed to feature-major.
    pub fn upload(client: &Client, x: &[f32], n: usize, d: usize) -> Self {
        assert_eq!(x.len(), n * d, "points: data size mismatch");
        let mut t = vec![0.0f32; n * d];
        for i in 0..n {
            for f in 0..d {
                t[f * n + i] = x[i * d + f];
            }
        }
        Self { handle: buffer::upload(client, &t), n, d }
    }

    /// The points `index` (in that order), gathered on the device.
    pub fn gather(&self, client: &Client, index: &[u32]) -> Self {
        let (n, d, m) = (self.n, self.d, index.len());
        let out = buffer::empty::<f32>(client, m * d);
        if m > 0 {
            let geom = LaunchGeometry::elementwise(client, m * d);
            // SAFETY: `handle` holds `d · n`, `index` `m` (all < n), `out` `d · m` values
            unsafe {
                gather_columns_kernel::launch::<f32>(
                    client,
                    geom.cube_count,
                    geom.cube_dim,
                    BufferArg::from_raw_parts(self.handle.clone(), d * n),
                    BufferArg::from_raw_parts(buffer::upload(client, index), m),
                    BufferArg::from_raw_parts(out.clone(), m * d),
                    n as u32,
                    m as u32,
                    d as u32,
                );
            }
        }
        Self { handle: out, n: m, d }
    }

    /// Features of point `i` (`d` values; reads only those).
    pub fn point(&self, client: &Client, i: usize) -> Vec<f32> {
        let one = self.gather(client, &[i as u32]);
        buffer::download_prefix::<f32>(client, one.handle, self.d)
    }
}

/// Block sums of the first `n` values of a device buffer (`f32`), [`SUM_BLOCK`] values per block,
/// read back for the host to add in `f64`.
pub fn block_sums(client: &Client, values: &Handle, n: usize) -> Vec<f32> {
    let blocks = n.div_ceil(SUM_BLOCK).max(1);
    let sums = buffer::empty::<f32>(client, blocks);
    let geom = LaunchGeometry::elementwise(client, blocks);
    // SAFETY: `values` holds at least `n` values, `sums` `blocks`
    unsafe {
        block_sums_kernel::launch::<f32>(
            client,
            geom.cube_count,
            geom.cube_dim,
            BufferArg::from_raw_parts(values.clone(), n.max(1)),
            BufferArg::from_raw_parts(sums.clone(), blocks),
            n as u32,
            SUM_BLOCK as u32,
            blocks as u32,
        );
    }
    buffer::download_prefix::<f32>(client, sums, blocks)
}

/// `Σ` of the first `n` values of a device buffer, in `f64` over [`block_sums`].
pub fn device_sum(client: &Client, values: &Handle, n: usize) -> f64 {
    block_sums(client, values, n).iter().map(|&v| v as f64).sum()
}

/// Bytes of dots a [`nearest_by_norms`] block may hold.
const DOTS_BLOCK_BYTES: usize = 64 << 20;

/// Whether the norm identity beat the element-by-element nearest-centre search on both cuda and
/// wgpu at this size (`bench_cluster`): `d ≥ 48`, or `d ≥ 32` with `k ≥ 128`.
pub(crate) fn prefers_norm_identity(d: usize, k: usize) -> bool {
    d >= 48 || (d >= 32 && k >= 128)
}

/// The nearest of the `k` `centres` (`[k, d]` on the device) for the points `range`, by
/// `‖x‖² + ‖c‖² − 2 x·c` with one matmul per block: `label[i]` and `dist[i]` (clamped at 0) for `i`
/// in `range` (both buffers hold `n`).
pub(crate) fn nearest_by_norms(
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
