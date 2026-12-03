//! The discrete wavelet transform (Haar): a multi-level decomposition of a signal into
//! approximation and detail coefficients, energy-preserving (orthonormal). Each level halves the
//! approximation: after `levels` levels, coefficient `0..n >> levels` is the approximation, then
//! the details from the coarsest level to the finest. Feature extraction of spike waveforms
//! (Wave_Clus) uses it, as can any transient detector.
//!
//! - [`haar_dwt`]: one signal on the host.
//! - [`execute_haar_dwt`]: every row of a `[rows, n]` device buffer, one kernel launch per level
//!   ([`kernels::haar_level_kernel`]); the same coefficients as [`haar_dwt`] row by row.

mod host;
pub mod kernels;

use cubecl::prelude::*;
use cubecl::server::Handle;

pub use host::haar_dwt;
use kernels::haar_level_kernel;

use crate::base::compute::LaunchGeometry;
use crate::core::{DspFloat, buffer};

/// The Haar transform of `levels` levels (at least one; fewer when a row runs out of pairs) of
/// every row of `input` (`[rows, n]` of `F` on `client`'s device), as a new `[rows, n]` buffer.
pub fn execute_haar_dwt<F: DspFloat>(client: &Client, input: &Handle, rows: usize, n: usize, levels: usize) -> Handle {
    let total = rows * n;
    let mut current = buffer::empty::<F>(client, total.max(1));
    let mut next = buffer::empty::<F>(client, total.max(1));
    if total == 0 {
        return current;
    }
    let geom = LaunchGeometry::elementwise(client, total);
    let mut source = input.clone();
    let mut len = n;
    let mut done = 0;
    while done < levels.max(1) && len / 2 > 0 {
        // SAFETY: `source` and `next` hold `rows · n` values
        unsafe {
            haar_level_kernel::launch::<F>(
                client,
                geom.cube_count.clone(),
                geom.cube_dim,
                BufferArg::from_raw_parts(source.clone(), total),
                BufferArg::from_raw_parts(next.clone(), total),
                n as u32,
                len as u32,
                total as u32,
            );
        }
        std::mem::swap(&mut current, &mut next);
        source = current.clone();
        len /= 2;
        done += 1;
    }
    if done == 0 {
        // Nothing to pair: the rows as they are
        return input.clone();
    }
    current
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::base::compute::{ComputeTarget, ComputeTask};

    #[test]
    fn device_rows_match_the_host_transform() {
        struct Task;
        impl ComputeTask for Task {
            type Output = Vec<f32>;
            fn run(self, client: Client) -> Vec<f32> {
                let rows: Vec<f32> = (0..3 * 13).map(|i| ((i * 37) % 17) as f32 - 8.0).collect();
                let input = buffer::upload(&client, &rows);
                buffer::download::<f32>(&client, execute_haar_dwt::<f32>(&client, &input, 3, 13, 3))
            }
        }
        let rows: Vec<f32> = (0..3 * 13).map(|i| ((i * 37) % 17) as f32 - 8.0).collect();
        let expected: Vec<f32> = rows.chunks(13).flat_map(|r| haar_dwt(r, 3)).collect();
        for target in ComputeTarget::for_tests() {
            let got = target.run(Task).expect("runtime");
            for (g, e) in got.iter().zip(&expected) {
                assert!((g - e).abs() < 1e-4, "{}: {g} vs {e}", target.name());
            }
        }
    }
}
