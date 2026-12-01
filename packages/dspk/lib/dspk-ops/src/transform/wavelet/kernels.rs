//! Kernels of the Haar wavelet transform ([`super::execute_haar_dwt`]).

use cubecl::prelude::*;

use crate::base::compute::element_position;

/// One level of the Haar transform of every row of `input` (`[rows, n]`) into `output`: the first
/// `2 · half` coefficients of the level (`len` the level's length, `half = len / 2`) become
/// `half` approximations `(a + b) / √2` followed by `half` details `(a − b) / √2` of the pairs
/// `(input[2i], input[2i + 1])`; every coefficient past them is copied (the details of earlier
/// levels, and an odd sample). One unit per element.
#[cube(launch)]
pub fn haar_level_kernel<F: Float>(input: &[F], output: &mut [F], n: u32, len: u32, total: u32) {
    let pos = element_position() as u32;
    if pos < total {
        let row = pos / n;
        let j = pos % n;
        let base = row * n;
        let half = len / 2u32;
        let inv_sqrt2 = F::new(core::f32::consts::FRAC_1_SQRT_2);
        if j < half {
            let a = input[(base + 2u32 * j) as usize];
            let b = input[(base + 2u32 * j + 1u32) as usize];
            output[pos as usize] = (a + b) * inv_sqrt2;
        } else if j < 2u32 * half {
            let i = j - half;
            let a = input[(base + 2u32 * i) as usize];
            let b = input[(base + 2u32 * i + 1u32) as usize];
            output[pos as usize] = (a - b) * inv_sqrt2;
        } else {
            output[pos as usize] = input[pos as usize];
        }
    }
}
