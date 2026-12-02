use crate::base::compute::element_position;
use cubecl::prelude::*;

use super::unpack::{FLOAT, UNSIGNED};

/// [`unpack_stored_kernel`](super::unpack_stored_kernel) from time-major frames: `words` holds
/// `total / rows` frames of `width` interleaved values, and row `r` of the output (`num_samples`
/// long) is frame value `cols[r]`, scaled with `gains[r]` and `offsets[r]`.
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
pub fn unpack_frames_kernel<F: Float>(
    words: &[u32],
    cols: &[u32],
    gains: &[F],
    offsets: &[F],
    output: &mut [F],
    num_samples: u32,
    width: u32,
    total: u32,
    #[comptime] bytes: u32,
    #[comptime] kind: u32,
) {
    let idx = element_position() as u32;
    if idx < total {
        let row = idx / num_samples;
        let at = (idx - row * num_samples) * width + cols[row as usize];
        let per_word = comptime!(4 / bytes);
        let bits = comptime!(bytes * 8);
        let raw = if comptime!(bytes == 4) {
            words[at as usize]
        } else if comptime!(bytes == 3) {
            let first = at * 3u32;
            let word = first / 4u32;
            let shift = (first % 4u32) * 8u32;
            let mut value = words[word as usize] >> shift;
            if shift > 8u32 {
                value |= words[(word + 1u32) as usize] << (32u32 - shift);
            }
            value & 0x00FF_FFFFu32
        } else {
            let word = words[(at / per_word) as usize];
            let shift = (at % per_word) * bits;
            (word >> shift) & comptime!((1u32 << (bytes * 8)) - 1)
        };
        let value = if comptime!(kind == FLOAT) {
            F::cast_from(f32::reinterpret(raw))
        } else if comptime!(kind == UNSIGNED) {
            F::cast_from(raw)
        } else if comptime!(bytes == 4) {
            if raw >= 0x8000_0000u32 { -F::cast_from((!raw) + 1u32) } else { F::cast_from(raw) }
        } else {
            let half = comptime!(1u32 << (bytes * 8 - 1));
            if raw >= half {
                F::cast_from(raw) - F::cast_from(comptime!(1u32 << (bytes * 8)))
            } else {
                F::cast_from(raw)
            }
        };
        output[idx as usize] = value * gains[row as usize] + offsets[row as usize];
    }
}
