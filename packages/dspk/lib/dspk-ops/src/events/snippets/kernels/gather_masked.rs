use cubecl::prelude::*;

use crate::base::compute::element_position;
use crate::linalg::NO_CHANNEL;

/// One unit per element `(j, s, k)` of `out` (`[events, width, max_neighbours]`): sample
/// `ev_samples[j] − n_before + s` of the `k`-th neighbourhood channel of `ev_channels[j]` (`table`,
/// padded with [`NO_CHANNEL`], which gives 0). The caller keeps every window inside the trace.
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
pub fn gather_masked_kernel<F: Float>(
    trace: &[F],
    ev_samples: &[u32],
    ev_channels: &[u32],
    table: &[u32],
    out: &mut [F],
    total: u32,
    samples: u32,
    width: u32,
    max_neighbours: u32,
    n_before: u32,
) {
    let e = element_position() as u32;
    if e < total {
        let k = e % max_neighbours;
        let s = (e / max_neighbours) % width;
        let j = e / (max_neighbours * width);
        let nb = table[(ev_channels[j as usize] * max_neighbours + k) as usize];
        let mut v = F::new(0.0f32);
        if nb != NO_CHANNEL {
            v = trace[(nb * samples + ev_samples[j as usize] + s - n_before) as usize];
        }
        out[e as usize] = v;
    }
}
