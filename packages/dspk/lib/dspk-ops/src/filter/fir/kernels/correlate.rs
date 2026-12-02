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

/// `rev[k] = kernel[len − 1 − k]`: the taps of the causal FIR whose output, shifted, is the
/// correlation with `kernel`.
#[cube(launch)]
pub fn reverse_taps_kernel<F: Float>(kernel: &[F], rev: &mut [F], len: u32) {
    let k = element_position() as u32;
    if k < len {
        rev[k as usize] = kernel[(len - 1u32 - k) as usize];
    }
}

/// One unit per element `(c, i)` of `out`: `y[c, i + len − 1]` (the causal FIR with reversed taps
/// at the last sample of the window starting at `i`) for `i + len ≤ samples`, 0 past it.
#[cube(launch)]
pub fn valid_shift_kernel<F: Float>(y: &[F], out: &mut [F], samples: u32, len: u32, total: u32) {
    let e = element_position() as u32;
    if e < total {
        let c = e / samples;
        let i = e - c * samples;
        let mut v = F::new(0.0f32);
        if i + len <= samples {
            v = y[(e + len - 1u32) as usize];
        }
        out[e as usize] = v;
    }
}
