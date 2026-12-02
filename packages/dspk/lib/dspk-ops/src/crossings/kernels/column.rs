use cubecl::prelude::*;

/// `out[ch] = trace[ch · num_samples + col]`: one column of a `[channels, samples]` buffer.
#[cube(launch)]
pub fn column_kernel<F: Float>(trace: &[F], out: &mut [F], num_channels: u32, num_samples: u32, col: u32) {
    let ch = ABSOLUTE_POS_X;
    if ch < num_channels {
        out[ch as usize] = trace[(ch * num_samples + col) as usize];
    }
}
