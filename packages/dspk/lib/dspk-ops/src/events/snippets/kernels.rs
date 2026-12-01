//! Kernels of the snippet extractors: the sinc-realigned one ([`super::execute_extract_sinc_in_vram`]:
//! one unit per event finds its trough shift, one unit per output sample applies the taps) and the
//! masked gather ([`super::execute_gather_masked`]).

use cubecl::prelude::*;

use crate::base::compute::element_position;
use crate::linalg::NO_CHANNEL;

/// Denominator below which the three samples around a trough count as flat (no shift).
const PARABOLA_FLAT: f32 = 1e-12;

/// One unit per spike: the parabolic sub-sample offset `δ ∈ [−½, ½]` of the trough at
/// `center_samples[i]` on `primary_channels[i]` (trough at `center + δ`).
#[cube(launch)]
pub fn trough_shift_kernel<F: Float>(
    trace: &[F],
    primary_channels: &[u32],
    center_samples: &[u32],
    shifts: &mut [F],
    num_samples: u32,
    num_spikes: u32,
) {
    let i = element_position() as u32;
    if i < num_spikes {
        let base = primary_channels[i as usize] * num_samples + center_samples[i as usize];
        let y_prev = trace[(base - 1u32) as usize];
        let y_mid = trace[base as usize];
        let y_next = trace[(base + 1u32) as usize];
        let denom = F::new(2.0f32) * (y_prev - F::new(2.0f32) * y_mid + y_next);
        let mut shift = F::new(0.0f32);
        if F::abs(denom) > F::new(PARABOLA_FLAT) {
            shift = F::clamp((y_prev - y_next) / denom, F::new(-0.5f32), F::new(0.5f32));
        }
        shifts[i as usize] = shift;
    }
}

/// One unit per output sample of `[num_spikes, k_neighbors, snippet_len]`: sample
/// `center − pre + s` of the `k`-th neighbour of the spike's primary channel, as
/// `Σₘ taps[m] · x[· + m − radius]` when `apply_shift` (so the trough lands on sample `pre`), else
/// copied. Spikes were checked to fit (with the taps) beforehand.
#[cube(launch)]
pub fn extract_snippets_kernel<F: Float>(
    trace: &[F],
    knn_table: &[u32],
    primary_channels: &[u32],
    center_samples: &[u32],
    taps: &[F],
    out_snippets: &mut [F],
    num_samples: u32,
    num_spikes: u32,
    k_neighbors: u32,
    pre_samples: u32,
    snippet_len: u32,
    apply_shift: u32,
    #[comptime] radius: u32,
) {
    let tid = element_position() as u32;
    let per_spike = k_neighbors * snippet_len;
    if tid < num_spikes * per_spike {
        let spike = tid / per_spike;
        let rem = tid - spike * per_spike;
        let k = rem / snippet_len;
        let s = rem - k * snippet_len;
        let primary = primary_channels[spike as usize];
        let neighbour = knn_table[(primary * k_neighbors + k) as usize];
        let pos = neighbour * num_samples + center_samples[spike as usize] - pre_samples + s;
        if apply_shift == 0u32 {
            out_snippets[tid as usize] = trace[pos as usize];
        } else {
            let n = 2 * radius + 1;
            let tap_base = spike * n;
            let mut sum = F::new(0.0f32);
            #[unroll]
            for m in 0..n {
                sum += taps[(tap_base + m) as usize] * trace[(pos + m - radius) as usize];
            }
            out_snippets[tid as usize] = sum;
        }
    }
}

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
