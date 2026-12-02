//! The original assignment kernels: one unit per point, `‖x − c‖²` element by element for every
//! centre. k-means and e-means' final pass use [`nearest`]; e-means' mini-batches [`batch_labels`].

use crate::base::compute::LaunchGeometry;
use crate::cluster::kernels::emeans::batch_nearest_kernel;
use crate::cluster::kernels::points::nearest_centre_kernel;
use crate::cluster::points::DevicePoints;
use cubecl::prelude::*;
use cubecl::server::Handle;

/// Every point's nearest of the `k` `centres` (`[k, d]` on the device) into `label` and its
/// squared distance into `dist` (`n` values each).
pub(crate) fn nearest(
    client: &Client,
    points: &DevicePoints,
    centres: &Handle,
    k: usize,
    label: &Handle,
    dist: &Handle,
) {
    let (n, d) = (points.n, points.d);
    let geom = LaunchGeometry::elementwise(client, n);
    // SAFETY: `points` holds `d · n`, `centres` `k · d`, `label` and `dist` `n` values
    unsafe {
        nearest_centre_kernel::launch::<f32>(
            client,
            geom.cube_count,
            geom.cube_dim,
            BufferArg::from_raw_parts(points.handle.clone(), d * n),
            BufferArg::from_raw_parts(centres.clone(), k * d),
            BufferArg::from_raw_parts(label.clone(), n),
            BufferArg::from_raw_parts(dist.clone(), n),
            n as u32,
            d as u32,
            k as u32,
        );
    }
}

/// The nearest centre of the points `[start, start + len)` into `label` (labels only).
pub(crate) fn batch_labels(
    client: &Client,
    points: &DevicePoints,
    centres: &Handle,
    k: usize,
    start: usize,
    len: usize,
    label: &Handle,
) {
    let (n, d) = (points.n, points.d);
    let geom = LaunchGeometry::elementwise(client, len);
    // SAFETY: `points` holds `d · n`, `centres` `k · d`, `label` `n` values; `start + len ≤ n`
    unsafe {
        batch_nearest_kernel::launch::<f32>(
            client,
            geom.cube_count,
            geom.cube_dim,
            BufferArg::from_raw_parts(points.handle.clone(), d * n),
            BufferArg::from_raw_parts(centres.clone(), k * d),
            BufferArg::from_raw_parts(label.clone(), n),
            n as u32,
            start as u32,
            len as u32,
            d as u32,
            k as u32,
        );
    }
}
