//! Kernels of [`crate::snippets`].

use cubecl::prelude::*;
use dspk_ops::base::compute::element_position;

use crate::detect::kernels::NO_CHANNEL;

/// One unit per element `(i, s, k)` of a batch of masked snippets: row `rows[i]` of `compact`
/// (`[_, width, max_neighbours]`, channel row `row_channels[i]` of `table`) written to `dense`
/// (`[batch, width, channels]`, zeroed by the caller) at its channel. Padding slots write nothing.
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
pub fn scatter_snippets_kernel<F: Float>(
    compact: &[F],
    rows: &[u32],
    row_channels: &[u32],
    table: &[u32],
    dense: &mut [F],
    total: u32,
    width: u32,
    max_neighbours: u32,
    channels: u32,
) {
    let e = element_position() as u32;
    if e < total {
        let k = e % max_neighbours;
        let s = (e / max_neighbours) % width;
        let i = e / (max_neighbours * width);
        let nb = table[(row_channels[i as usize] * max_neighbours + k) as usize];
        if nb != NO_CHANNEL {
            let src = (rows[i as usize] * width + s) * max_neighbours + k;
            dense[((i * width + s) * channels + nb) as usize] = compact[src as usize];
        }
    }
}
