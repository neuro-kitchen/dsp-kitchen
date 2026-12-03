//! The valid part of the correlation of every channel with one short kernel:
//! `out[c, i] = Σₖ kernel[k] · x[c, i + k]` for `i + len ≤ samples`, 0 past it (no edge
//! extension, unlike the FIR filters). Matched filtering correlates with a prototype waveform this
//! way.

use cubecl::prelude::*;
use cubecl::server::Handle;

use super::kernels::correlate::{correlate_valid_kernel, reverse_taps_kernel, valid_shift_kernel};
use super::{FirKernel, execute_fir_with};
use crate::base::compute::LaunchGeometry;
use crate::core::{DspFloat, EdgeMode, buffer};

/// How [`execute_correlate_valid_with`] computes the correlation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CorrelateKernel {
    /// One unit per output, a plain loop over the kernel.
    Naive,
    /// A causal FIR with the taps reversed (the FIR set: `None` autotuned among direct, tiled,
    /// vector and overlap-save), then the output shifted by `len − 1` and its tail zeroed.
    Fir(Option<FirKernel>),
}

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
    execute_correlate_valid_with::<F>(client, x, channels, samples, kernel, len, CorrelateKernel::Naive)
}

/// [`execute_correlate_valid`] by `how`; for benchmarks and tests.
pub fn execute_correlate_valid_with<F: DspFloat>(
    client: &Client,
    x: &Handle,
    channels: usize,
    samples: usize,
    kernel: &Handle,
    len: usize,
    how: CorrelateKernel,
) -> Handle {
    if let CorrelateKernel::Fir(fir) = how
        && len > 0
    {
        return through_fir::<F>(client, x, channels, samples, kernel, len, fir);
    }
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

/// The correlation as a causal FIR with reversed taps, shifted (the edge mode never matters: the
/// samples it extends are the ones the shift drops).
fn through_fir<F: DspFloat>(
    client: &Client,
    x: &Handle,
    channels: usize,
    samples: usize,
    kernel: &Handle,
    len: usize,
    fir: Option<FirKernel>,
) -> Handle {
    let total = channels * samples;
    let rev = buffer::empty::<F>(client, len);
    let y = buffer::empty::<F>(client, total.max(1));
    let out = buffer::empty::<F>(client, total.max(1));
    let g = LaunchGeometry::elementwise(client, len);
    // SAFETY: `kernel` and `rev` hold `len` values
    unsafe {
        reverse_taps_kernel::launch::<F>(
            client,
            g.cube_count,
            g.cube_dim,
            BufferArg::from_raw_parts(kernel.clone(), len),
            BufferArg::from_raw_parts(rev.clone(), len),
            len as u32,
        );
    }
    execute_fir_with::<F>(client, x, &y, &rev, channels, samples, len, EdgeMode::Zeros, fir);
    let g = LaunchGeometry::elementwise(client, total);
    // SAFETY: `y` and `out` hold `channels · samples` values; reads stay inside the row
    unsafe {
        valid_shift_kernel::launch::<F>(
            client,
            g.cube_count,
            g.cube_dim,
            BufferArg::from_raw_parts(y.clone(), total),
            BufferArg::from_raw_parts(out.clone(), total),
            samples as u32,
            len as u32,
            total as u32,
        );
    }
    out
}
