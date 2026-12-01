//! Kernel of the valid-part correlation ([`crate::filter::fir::correlate`]).

use cubecl::prelude::*;

use crate::base::compute::element_position;

/// One unit per element `(c, i)` of `out` (`[channels, samples]`): `Σₖ kernel[k] · x[c, i + k]`
/// for `i + len ≤ samples` (the correlation's valid part), 0 past it.
#[cube(launch)]
pub fn correlate_valid_kernel<F: Float>(x: &[F], kernel: &[F], out: &mut [F], samples: u32, len: u32, total: u32) {
    let e = element_position() as u32;
    if e < total {
        let c = e / samples;
        let i = e - c * samples;
        let mut acc = F::new(0.0f32);
        if i + len <= samples {
            let base = c * samples + i;
            let mut k = 0u32;
            while k < len {
                acc += kernel[k as usize] * x[(base + k) as usize];
                k += 1u32;
            }
        }
        out[e as usize] = acc;
    }
}
