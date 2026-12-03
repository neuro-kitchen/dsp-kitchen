use super::kernels::snippet_peak_to_peak_kernel;
use crate::base::compute::LaunchGeometry;
use cubecl::prelude::*;

/// Peak-to-peak height per `(spike, neighbour)` of extracted `[spikes, k_neighbors, snippet_len]`
/// snippets in VRAM, downloaded (`spikes × k_neighbors` values: what localisation needs, not the
/// waveforms).
pub fn execute_snippet_peak_to_peak(
    client: &Client,
    snippets: &cubecl::server::Handle,
    spikes: usize,
    k_neighbors: usize,
    snippet_len: usize,
) -> Vec<f32> {
    let rows = spikes * k_neighbors;
    if rows == 0 || snippet_len == 0 {
        return Vec::new();
    }
    let out = client.empty(rows * std::mem::size_of::<f32>());
    let geom = LaunchGeometry::elementwise(client, rows);
    unsafe {
        snippet_peak_to_peak_kernel::launch(
            client,
            geom.cube_count,
            geom.cube_dim,
            BufferArg::from_raw_parts(snippets.clone(), rows * snippet_len),
            BufferArg::from_raw_parts(out.clone(), rows),
            rows as u32,
            snippet_len as u32,
        );
    }
    f32::from_bytes(&client.read_one(out).expect("VRAM read peak-to-peak")).to_vec()
}
