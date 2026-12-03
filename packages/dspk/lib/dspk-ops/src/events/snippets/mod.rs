//! Snippets around events: the window `[t − pre, t + post)` of each event on the channels it
//! spans, realigned so its sub-sample trough lands on sample `pre` (a parabola through the three
//! samples around it, then the windowed-sinc fractional delay of [`crate::resampler`]).
//!
//! - On the host, row by row: [`trough_offset`], [`cut_row`], [`window_fits`].
//! - On the device: [`execute_extract_sinc_in_vram`] (a `[events, k, pre + post]` tensor, realigned)
//!   and [`execute_gather_masked`] (a `[events, width, max_neighbours]` tensor on a padded
//!   neighbour table, as cut).

mod device;
pub mod kernels;

pub use device::{VramSnippets, execute_extract_sinc_in_vram, execute_gather_masked};

use crate::math::parabolic_vertex_offset;
use crate::resampler::fractional_delay;

/// Half-width of the windowed-sinc kernel used for snippet realignment (taps `−5..=5`).
pub const SINC_KERNEL_RADIUS: usize = 5;

/// Samples a snippet `[center − pre, center + post)` needs beyond its window on each side: the
/// sinc taps when realigning, else the ±1 neighbours of the parabolic trough fit.
pub fn extraction_margin(sinc_shift: bool) -> usize {
    if sinc_shift { SINC_KERNEL_RADIUS.max(1) } else { 1 }
}

/// Whether a window around `center` (plus [`extraction_margin`]) lies inside `0..samples`.
pub fn window_fits(center: usize, samples: usize, pre: usize, post: usize, sinc_shift: bool) -> bool {
    let m = extraction_margin(sinc_shift);
    center >= pre + m && center + post + m <= samples
}

/// Parabolic sub-sample trough offset `δ` on `row` at `center` (trough at `center + δ`).
pub fn trough_offset(row: &[f32], center: usize) -> f32 {
    parabolic_vertex_offset(row[center - 1], row[center], row[center + 1])
}

/// Copies `[center − pre, center − pre + out.len())` of `row` into `out`, realigned by `+δ` so the
/// trough at `center + δ` lands on `out[pre]` when `shift` is given.
pub fn cut_row(row: &[f32], center: usize, pre: usize, shift: Option<f32>, out: &mut [f32]) {
    let start = center - pre;
    match shift {
        Some(delta) => fractional_delay(row, start, delta, SINC_KERNEL_RADIUS, out),
        None => out.copy_from_slice(&row[start..start + out.len()]),
    }
}
