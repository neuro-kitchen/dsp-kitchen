//! The overlap-save FIR's kernels ([`super::super::overlap_save`]): the padded taps, the
//! frames gathered from the trace, the spectra multiplied, and the valid samples scattered back.

use cubecl::prelude::*;

use crate::base::compute::element_position;
use crate::core::kernels::edge::read_extended;

/// `padded[i]`: the filter for a causal convolution (`taps` as they are, or reversed when
/// `centered`), zero past `num_taps`.
#[cube(launch)]
pub fn ols_taps_kernel<F: Float>(taps: &[F], padded: &mut [F], num_taps: u32, n_fft: u32, #[comptime] centered: bool) {
    let i = element_position() as u32;
    if i < n_fft {
        let mut v = F::new(0.0f32);
        if i < num_taps {
            if comptime!(centered) {
                v = taps[(num_taps - 1u32 - i) as usize];
            } else {
                v = taps[i as usize];
            }
        }
        padded[i as usize] = v;
    }
}

/// Frame `f` of row `c` holds extended samples `f · step ..+ n_fft` (zero past `limit`).
#[cube(launch)]
pub fn ols_gather_kernel<F: Float>(
    input: &[F],
    frames: &mut [F],
    samples: u32,
    pad: u32,
    limit: u32,
    step: u32,
    n_fft: u32,
    frames_per_row: u32,
    total: u32,
    #[comptime] edge: u32,
) {
    let i = element_position() as u32;
    if i < total {
        let n = i % n_fft;
        let row = i / n_fft;
        let f = row % frames_per_row;
        let c = row / frames_per_row;
        let u = f * step + n;
        let mut v = F::new(0.0f32);
        if u < limit {
            v = read_extended::<F>(input, (c * samples) as usize, samples, pad, u, edge);
        }
        frames[i as usize] = v;
    }
}

/// Each frame's spectrum times the filter's (complex).
#[cube(launch)]
pub fn ols_multiply_kernel<F: Float>(re: &mut [F], im: &mut [F], h_re: &[F], h_im: &[F], bins: u32, total: u32) {
    let i = element_position() as u32;
    if i < total {
        let k = (i % bins) as usize;
        let (a, b) = (re[i as usize], im[i as usize]);
        let (c, d) = (h_re[k], h_im[k]);
        re[i as usize] = a * c - b * d;
        im[i as usize] = a * d + b * c;
    }
}

/// Output `t` of row `c` is sample `skip + t % step` of frame `t / step`.
#[cube(launch)]
pub fn ols_scatter_kernel<F: Float>(
    filtered: &[F],
    output: &mut [F],
    samples: u32,
    step: u32,
    n_fft: u32,
    frames_per_row: u32,
    skip: u32,
    total: u32,
) {
    let i = element_position() as u32;
    if i < total {
        let c = i / samples;
        let t = i % samples;
        let f = t / step;
        output[i as usize] = filtered[((c * frames_per_row + f) * n_fft + skip + t % step) as usize];
    }
}
