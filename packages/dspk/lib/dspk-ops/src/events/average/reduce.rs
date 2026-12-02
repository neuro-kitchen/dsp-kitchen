use super::kernels::grouped_welford_kernel;
use crate::base::compute::LaunchGeometry;
use cubecl::prelude::*;

/// Per-channel batch moments downloaded from VRAM: `counts[channels]`, and `mean` / `m2` of
/// shape `[channels, k_neighbors, snippet_len]`.
pub struct BatchTemplateStats {
    pub counts: Vec<u32>,
    pub mean: Vec<f32>,
    pub m2: Vec<f32>,
}

/// The per-channel moments of extracted snippets ([`super::kernels::grouped_welford_kernel`] on
/// windows already cut), downloaded.
/// `primary_channels[i]` is the primary channel of snippet `i`; snippets on channels
/// `>= channels` are ignored.
pub fn execute_reduce_templates_in_vram(
    client: &Client,
    snippets_handle: &cubecl::server::Handle,
    primary_channels: &[u32],
    channels: usize,
    k_neighbors: usize,
    snippet_len: usize,
) -> BatchTemplateStats {
    let num_spikes = primary_channels.len();
    let elems_per_spike = k_neighbors * snippet_len;
    let total_slots = channels * elems_per_spike;

    // Counting sort of the snippets by primary channel.
    let mut counts = vec![0u32; channels];
    for &ch in primary_channels {
        if let Some(c) = counts.get_mut(ch as usize) {
            *c += 1;
        }
    }
    let mut offsets = vec![0u32; channels + 1];
    for ch in 0..channels {
        offsets[ch + 1] = offsets[ch] + counts[ch];
    }
    let mut cursor = offsets.clone();
    let mut order = vec![0u32; offsets[channels] as usize];
    for (i, &ch) in primary_channels.iter().enumerate() {
        let ch = ch as usize;
        if ch < channels {
            order[cursor[ch] as usize] = i as u32;
            cursor[ch] += 1;
        }
    }
    if order.is_empty() || total_slots == 0 {
        return BatchTemplateStats { counts, mean: vec![0.0; total_slots], m2: vec![0.0; total_slots] };
    }

    let order_handle = client.create_from_slice(u32::as_bytes(&order));
    let offsets_handle = client.create_from_slice(u32::as_bytes(&offsets));
    let out_mean_handle = crate::core::buffer::zeros::<f32>(client, total_slots);
    let out_m2_handle = crate::core::buffer::zeros::<f32>(client, total_slots);
    let prev = crate::core::buffer::zeros::<u32>(client, channels);

    let geom = LaunchGeometry::elementwise(client, total_slots);
    // SAFETY: every array is passed with the length it was created with (`peak_samples` unused)
    unsafe {
        grouped_welford_kernel::launch::<f32>(
            client,
            geom.cube_count,
            geom.cube_dim,
            BufferArg::from_raw_parts(snippets_handle.clone(), num_spikes * elems_per_spike),
            BufferArg::from_raw_parts(order_handle.clone(), order.len()),
            BufferArg::from_raw_parts(order_handle, order.len()),
            BufferArg::from_raw_parts(offsets_handle, channels + 1),
            BufferArg::from_raw_parts(prev, channels),
            BufferArg::from_raw_parts(out_mean_handle.clone(), total_slots),
            BufferArg::from_raw_parts(out_m2_handle.clone(), total_slots),
            channels as u32,
            k_neighbors as u32,
            0,
            0,
            snippet_len as u32,
            false,
        );
    }

    let mean_bytes = client.read_one(out_mean_handle).expect("VRAM read mean");
    let m2_bytes = client.read_one(out_m2_handle).expect("VRAM read m2");
    BatchTemplateStats { counts, mean: f32::from_bytes(&mean_bytes).to_vec(), m2: f32::from_bytes(&m2_bytes).to_vec() }
}
