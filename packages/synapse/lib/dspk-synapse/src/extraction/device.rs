//! Snippets of deduplicated spikes on the device: dspk-ops' extractor
//! ([`dspk_ops::events::snippets::execute_extract_sinc_in_vram`]) on each spike's primary channel
//! and trough, rows on the probe neighbours of the KNN table.

use cubecl::prelude::*;
use dspk_ops::core::DspFloat;
pub use dspk_ops::events::snippets::VramSnippets;

use crate::detection::DeduplicatedSpike;

/// Extracts realigned snippets of `spikes` from the filtered trace on the device (`[channels,
/// samples]` of `F`) into a `[spikes, k_neighbors, pre + post]` device tensor, rows on the
/// channels of the primary channel's row of `knn_handle`. Spikes whose window leaves the trace
/// are skipped ([`VramSnippets::dropped`]); `None` when nothing is extracted.
#[allow(clippy::too_many_arguments)]
pub fn execute_extract_sinc_in_vram<F: DspFloat>(
    client: &Client,
    trace_handle: &cubecl::server::Handle,
    knn_handle: &cubecl::server::Handle,
    channels: usize,
    samples: usize,
    spikes: &[DeduplicatedSpike],
    k_neighbors: usize,
    pre_samples: usize,
    post_samples: usize,
    apply_sinc_shift: bool,
) -> Option<VramSnippets> {
    let events: Vec<(usize, u64)> = spikes.iter().map(|s| (s.primary_channel, s.sample_index)).collect();
    dspk_ops::events::snippets::execute_extract_sinc_in_vram::<F>(
        client,
        trace_handle,
        knn_handle,
        channels,
        samples,
        &events,
        k_neighbors,
        pre_samples,
        post_samples,
        apply_sinc_shift,
    )
}
