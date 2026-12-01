//! The valid part of the correlation of every channel with one short kernel:
//! `out[c, i] = Σₖ kernel[k] · x[c, i + k]` for `i + len ≤ samples`, 0 past it (no edge
//! extension, unlike the FIR filters). Matched filtering correlates with a prototype waveform this
//! way.

use cubecl::prelude::*;
use cubecl::server::Handle;

use super::kernels::correlate::correlate_valid_kernel;
use crate::base::compute::LaunchGeometry;
use crate::core::{DspFloat, buffer};

/// The valid correlation of `x` (`[channels, samples]` of `F`) with `kernel` (`len` values on the
/// device), as a new `[channels, samples]` buffer.
pub fn execute_correlate_valid<F: DspFloat>(
    client: &Client,
    x: &Handle,
    channels: usize,
    samples: usize,
    kernel: &Handle,
    len: usize,
) -> Handle {
    let total = channels * samples;
    let out = buffer::empty::<F>(client, total.max(1));
    let geom = LaunchGeometry::elementwise(client, total);
    // SAFETY: `x` and `out` hold `channels · samples` values, `kernel` `len`
    unsafe {
        correlate_valid_kernel::launch::<F>(
            client,
            geom.cube_count,
            geom.cube_dim,
            BufferArg::from_raw_parts(x.clone(), total),
            BufferArg::from_raw_parts(kernel.clone(), len),
            BufferArg::from_raw_parts(out.clone(), total),
            samples as u32,
            len as u32,
            total as u32,
        );
    }
    out
}
