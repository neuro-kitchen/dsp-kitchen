//! Rows gathered by index (channels of a channel-major buffer, vectors of a matrix).

use crate::base::compute::element_position;
use cubecl::prelude::*;

/// `out[r, f] = src[rows[r], f]`: rows of a row-major `[_, dim]` buffer gathered by index. One unit
/// per output element ([`fn@element_position`]).
#[cube(launch)]
pub fn gather_rows_kernel<F: Float>(src: &[F], rows: &[u32], out: &mut [F], dim: u32, total: u32) {
    let e = element_position() as u32;
    if e < total {
        let r = e / dim;
        let f = e - r * dim;
        out[e as usize] = src[(rows[r as usize] * dim + f) as usize];
    }
}

/// `out[i] = x[channels[i] · samples + at[i]]`: values of a `[channels, samples]` buffer at points.
#[cube(launch)]
pub fn gather_points_kernel<F: Float>(x: &[F], channels: &[u32], at: &[u32], out: &mut [F], samples: u32, n: u32) {
    let i = element_position() as u32;
    if i < n {
        out[i as usize] = x[(channels[i as usize] * samples + at[i as usize]) as usize];
    }
}
