//! The grouped running moments of event windows on the device: per group (a unit, a channel) and
//! per slot `(row, t)` of a window, Welford's running mean and `M₂` over the group's events, so no
//! large sums cancel in f32 and the state carries over batches exactly. One kernel, two gathers:
//! from the trace at the events' samples (rows are channels; the nearest edge sample past either
//! end), or from windows already cut (`[events, rows, width]`).

use cubecl::prelude::*;

use crate::base::compute::element_position;

/// One unit per slot `(g, r, t)` of `[groups, rows, width]`: continues the slot's mean and `M₂`
/// (`mean`, `m2`, after `prev_counts[g]` events) over group `g`'s events
/// (`spike_order[offsets[g]..offsets[g + 1]]`). `from_trace`: the value is `source[r, at]`
/// (`[rows, samples]`, `at = peak_samples[spike] − n_before + t`, clamped to the trace); else
/// `source[spike, r, t]` (`peak_samples`, `samples` and `n_before` unused).
#[cube(launch)]
// A cube function declares the value before the comptime branch that sets it
#[allow(clippy::too_many_arguments, unused_assignments)]
pub fn grouped_welford_kernel<F: Float>(
    source: &[F],
    peak_samples: &[u32],
    spike_order: &[u32],
    offsets: &[u32],
    prev_counts: &[u32],
    mean: &mut [F],
    m2: &mut [F],
    groups: u32,
    rows: u32,
    samples: u32,
    n_before: u32,
    width: u32,
    #[comptime] from_trace: bool,
) {
    let q = element_position() as u32;
    if q < groups * rows * width {
        let t = q % width;
        let r = (q / width) % rows;
        let g = q / (width * rows);
        let start = offsets[g as usize];
        let end = offsets[(g + 1u32) as usize];
        let mut mu = mean[q as usize];
        let mut acc = m2[q as usize];
        let mut n = prev_counts[g as usize];
        let mut j = start;
        while j < end {
            let spike = spike_order[j as usize];
            let mut x = F::new(0.0f32);
            if comptime!(from_trace) {
                let at = peak_samples[spike as usize] as i32 - n_before as i32 + t as i32;
                let mut s = 0u32;
                if at > 0i32 {
                    s = u32::min(at as u32, samples - 1u32);
                }
                x = source[(r * samples + s) as usize];
            } else {
                x = source[(spike * rows * width + r * width + t) as usize];
            }
            n += 1u32;
            let delta = x - mu;
            mu += delta / F::cast_from(n);
            acc += delta * (x - mu);
            j += 1u32;
        }
        mean[q as usize] = mu;
        m2[q as usize] = acc;
    }
}
