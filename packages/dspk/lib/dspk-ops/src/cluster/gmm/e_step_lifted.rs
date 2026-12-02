//! The lifted E-step (Turbo-GMM's form): with `φ(x) = [1, x, xᵢxⱼ (i ≤ j)]` a component's log density
//! is linear, `ln π_c N(x | μ_c, Σ_c) = φ(x) · θ_c`, so a block of spikes against every component is
//! one matmul `[rows, D] × [D, k]`, `D = 1 + d + d(d + 1)/2`. The terms cancel (`xᵀPx` against
//! `2xᵀPμ`), so `x` and `μ` are taken about the means' average first. Less exact than the distances
//! taken directly when components are narrow and far apart.

use crate::base::compute::LaunchGeometry;
use crate::core::buffer;
use crate::linalg::{MatrixView, matmul};
use cubecl::prelude::*;

use super::EStepBuffers;
use crate::cluster::kernels::gmm::{gmm_lift_kernel, gmm_responsibilities_kernel};

/// Bytes of lifted features one block may hold.
const BLOCK_BYTES: usize = 64 << 20;

/// Entries of `φ(x)` for `d` features.
pub(super) fn lifted_len(d: usize) -> usize {
    1 + d + d * (d + 1) / 2
}

/// [`super::e_step::run`] through the lifted form.
pub(super) fn run(client: &Client, bufs: &EStepBuffers, means: &[f32], precisions: &[f32], log_norms: &[f32]) {
    let EStepBuffers { n, d, k, .. } = *bufs;
    let width = lifted_len(d);
    let (center, theta) = parameters(means, precisions, log_norms, k, d);
    let block = (BLOCK_BYTES / 4 / width).max(64).min(n);
    let (center, theta) = (buffer::upload(client, &center), buffer::upload(client, &theta));
    let norms = buffer::upload(client, log_norms);
    let lifted = buffer::empty::<f32>(client, block * width);
    let lp = buffer::empty::<f32>(client, block * k);
    let rhs = MatrixView::batched_row_major(&theta, width * k, 1, width, k);
    for r0 in (0..n).step_by(block) {
        let rows = block.min(n - r0);
        let geom = LaunchGeometry::elementwise(client, rows);
        // SAFETY: every array is passed with the length it was created with
        unsafe {
            gmm_lift_kernel::launch::<f32>(
                client,
                geom.cube_count.clone(),
                geom.cube_dim,
                BufferArg::from_raw_parts(bufs.features.clone(), n * d),
                BufferArg::from_raw_parts(center.clone(), d),
                BufferArg::from_raw_parts(lifted.clone(), block * width),
                r0 as u32,
                rows as u32,
                d as u32,
            );
        }
        let lhs = MatrixView::strided(&lifted, block * width, 0, [1, rows, width], [0, width, 1]);
        matmul::<f32>(client, &lhs, &rhs, &lp, block * k);
        // SAFETY: as above
        unsafe {
            gmm_responsibilities_kernel::launch::<f32>(
                client,
                geom.cube_count,
                geom.cube_dim,
                BufferArg::from_raw_parts(lp.clone(), block * k),
                BufferArg::from_raw_parts(norms.clone(), k),
                BufferArg::from_raw_parts(bufs.resp.clone(), n * k),
                BufferArg::from_raw_parts(bufs.log_lik.clone(), n),
                BufferArg::from_raw_parts(bufs.mahal.clone(), n),
                r0 as u32,
                rows as u32,
                k as u32,
            );
        }
    }
}

/// The centre the features are taken about (`[d]`, the means' average) and `θ` (`[D, k]`), in
/// float64 until the end.
fn parameters(means: &[f32], precisions: &[f32], log_norms: &[f32], k: usize, d: usize) -> (Vec<f32>, Vec<f32>) {
    // Rounded first: the device subtracts exactly the centre `θ` was made for
    let center: Vec<f32> =
        (0..d).map(|f| ((0..k).map(|c| means[c * d + f] as f64).sum::<f64>() / k as f64) as f32).collect();
    let mut theta = vec![0.0f32; lifted_len(d) * k];
    for c in 0..k {
        let p = |r: usize, col: usize| {
            0.5 * (precisions[c * d * d + r * d + col] as f64 + precisions[c * d * d + col * d + r] as f64)
        };
        let mu: Vec<f64> = (0..d).map(|f| means[c * d + f] as f64 - center[f] as f64).collect();
        let pm: Vec<f64> = (0..d).map(|r| (0..d).map(|col| p(r, col) * mu[col]).sum()).collect();
        let quad: f64 = pm.iter().zip(&mu).map(|(a, b)| a * b).sum();
        theta[c] = (log_norms[c] as f64 - 0.5 * quad) as f32;
        for (f, v) in pm.iter().enumerate() {
            theta[(1 + f) * k + c] = *v as f32;
        }
        let mut at = 1 + d;
        for r in 0..d {
            for col in r..d {
                theta[at * k + c] = (if r == col { -0.5 * p(r, r) } else { -p(r, col) }) as f32;
                at += 1;
            }
        }
    }
    (center, theta)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `φ(x) · θ_c` on the host equals the log density taken directly, features far from 0.
    #[test]
    fn lifted_parameters_give_the_log_density() {
        let (k, d) = (2usize, 3usize);
        let means = [100.0f32, 101.0, 99.0, 102.0, 100.0, 98.0];
        let p = [2.0f32, 0.3, -0.2, 0.3, 1.5, 0.1, -0.2, 0.1, 0.8];
        let precisions: Vec<f32> = p.iter().chain(&p).copied().collect();
        let norms = [-1.0f32, -2.0];
        let (center, theta) = parameters(&means, &precisions, &norms, k, d);
        let x = [100.5f32, 100.2, 99.7];
        let y: Vec<f64> = (0..d).map(|f| (x[f] - center[f]) as f64).collect();
        let mut phi = vec![1.0f64];
        phi.extend(&y);
        for r in 0..d {
            phi.extend((r..d).map(|c| y[r] * y[c]));
        }
        for c in 0..k {
            let got: f64 = phi.iter().enumerate().map(|(i, v)| v * theta[i * k + c] as f64).sum();
            let dx: Vec<f64> = (0..d).map(|f| x[f] as f64 - means[c * d + f] as f64).collect();
            let q: f64 = (0..d * d).map(|e| dx[e / d] * p[e] as f64 * dx[e % d]).sum();
            let want = norms[c] as f64 - 0.5 * q;
            assert!((got - want).abs() < 1e-4, "{got} vs {want}");
        }
    }
}
