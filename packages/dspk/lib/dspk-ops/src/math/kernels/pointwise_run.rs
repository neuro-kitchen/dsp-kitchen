use cubecl::prelude::*;

use crate::base::compute::{apply_pointwise, element_position};

/// One unit per sample: a run of pointwise stages (`codes`, two `params` each) applied in turn
/// ([`crate::math::PointwiseRun`]).
#[cube(launch)]
pub fn pointwise_run_kernel<F: Float + CubeElement + LaunchArg>(
    input: &[F],
    output: &mut [F],
    codes: &[u32],
    params: &[F],
    count: u32,
) {
    let i = element_position();
    if i < input.len() {
        output[i] = apply_pointwise::<F>(input[i], codes, params, count);
    }
}
