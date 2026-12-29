//! Kernels of the per-section clustering ([`crate::clustering`]). Section points are feature-major
//! (`x[f · n + i]`, `f = slot · n_pcs + p`).

use cubecl::prelude::*;
use dspk_ops::base::compute::element_position;
use dspk_ops::core::DspFloat;

/// Section embedding: spike `i`'s features on its centre's `nc` channels (`feat[(i · nc + c) ·
/// np + p]`) go to the section's channel slots (`slots[i · nc + c]`): `x[(slot · np + p) · n + i]`
/// (`x` zeroed: channels a spike does not cover stay 0). One unit per `(i, c, p)`.
#[cube(launch)]
pub fn embed_section_kernel<F: Float>(feat: &[F], slots: &[u32], x: &mut [F], n: u32, nc: u32, np: u32) {
    let unit = element_position() as u32;
    if unit < n * nc * np {
        let i = unit / (nc * np);
        let rest = unit - i * nc * np;
        let c = rest / np;
        let p = rest - c * np;
        let slot = slots[(i * nc + c) as usize];
        x[((slot * np + p) * n + i) as usize] = feat[unit as usize];
    }
}

/// Compact weighted regression inputs of the `m = neg_len + n_pos` active points participating in
/// a merge-tree node (`active_idx[0..neg_len]` are the negative half, `active_idx[neg_len..m]`
/// the positive half): `xs[f · m + j] = √w · x[f · n + active_idx[j]]`. One unit per active point.
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
pub fn weigh_active_node_kernel<F: DspFloat>(
    x: &[F],
    active_idx: &[u32],
    xs: &mut [F],
    n: u32,
    m: u32,
    d: u32,
    neg_len: u32,
    root_w_neg: F,
    root_w_pos: F,
) {
    let j = element_position() as u32;
    if j < m {
        let i = active_idx[j as usize];
        let mut scale = root_w_pos;
        if j < neg_len {
            scale = root_w_neg;
        }
        let mut f = 0u32;
        while f < d {
            xs[(f * m + j) as usize] = scale * x[(f * n + i) as usize];
            f += 1u32;
        }
    }
}

/// Histogram of the active points' projections `u · x[active_idx[j]] + bias` in `bins` equal bins
/// over `[lo, hi]` (`hist` zeroed). One unit per active point `j < m`.
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
pub fn projection_histogram_active_kernel<F: DspFloat>(
    x: &[F],
    active_idx: &[u32],
    u: &[F],
    hist: &mut [Atomic<u32>],
    n: u32,
    m: u32,
    d: u32,
    bins: u32,
    bias: F,
    lo: F,
    hi: F,
) {
    let j = element_position() as u32;
    if j < m {
        let i = active_idx[j as usize];
        let mut p = bias;
        let mut f = 0u32;
        while f < d {
            p += u[f as usize] * x[(f * n + i) as usize];
            f += 1u32;
        }
        if p >= lo && p <= hi {
            let scaled = (p - lo) / (hi - lo) * F::cast_from(bins);
            let b = u32::min(u32::cast_from(F::floor(scaled)), bins - 1u32);
            Atomic::fetch_add(&hist[b as usize], 1u32);
        }
    }
}
