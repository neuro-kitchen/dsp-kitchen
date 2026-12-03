use crate::base::compute::{channel_position, sample_position};
use cubecl::prelude::*;

/// The energy of [`crate::events::detect::compute_neo_energy`] on a `[channels, samples]` buffer
/// (at least 3 samples): `max(x[t]² − x[t−1] · x[t+1], 0)`, the end samples their neighbour's.
#[cube(launch)]
pub fn neo_energy_kernel<F: Float>(input: &[F], output: &mut [F], num_channels: u32, num_samples: u32) {
    let t = sample_position();
    let ch = channel_position();
    if t < num_samples && ch < num_channels {
        let base = ch * num_samples;
        let at = base + clamp_interior(t, num_samples);
        let x = input[at as usize];
        let energy = x * x - input[(at - 1u32) as usize] * input[(at + 1u32) as usize];
        output[(base + t) as usize] = F::max(energy, F::new(0.0f32));
    }
}

#[cube]
fn clamp_interior(t: u32, num_samples: u32) -> u32 {
    let mut at = t;
    if t == 0u32 {
        at = 1u32;
    }
    if t + 1u32 == num_samples {
        at = t - 1u32;
    }
    at
}
