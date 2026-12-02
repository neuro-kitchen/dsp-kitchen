use cubecl::prelude::*;

/// One unit per stretch `i`: the largest signed value `s · x` over local samples
/// `starts[i]..ends[i]` of channel `channels[i]`, and where it is (the first such sample). An empty
/// stretch gives `−3e38` at its start.
#[cube(launch)]
pub fn stretch_extrema_kernel<F: Float + CubeElement + LaunchArg>(
    trace: &[F],
    channels: &[u32],
    starts: &[u32],
    ends: &[u32],
    out_values: &mut [F],
    out_indices: &mut [u32],
    num_stretches: u32,
    num_samples: u32,
    sign: F,
) {
    let i = ABSOLUTE_POS_X;
    if i < num_stretches {
        let row = channels[i as usize] * num_samples;
        let start = starts[i as usize];
        let mut best = F::new(-3.0e38f32);
        let mut at = start;
        let mut t = start;
        while t < ends[i as usize] {
            let v = sign * trace[(row + t) as usize];
            if v > best {
                best = v;
                at = t;
            }
            t += 1u32;
        }
        out_values[i as usize] = best;
        out_indices[i as usize] = at;
    }
}
