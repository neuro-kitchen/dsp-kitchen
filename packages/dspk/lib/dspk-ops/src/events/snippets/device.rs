//! Snippets around events in device memory, realigned to the sub-sample trough: one unit per
//! event finds its trough shift, the shifts become windowed-sinc taps once per event
//! ([`crate::resampler::fractional_delay_taps_device`]), one unit per output sample applies them.

use cubecl::prelude::*;

use super::kernels::{extract_snippets_kernel, gather_masked_kernel, trough_shift_kernel};
use super::{SINC_KERNEL_RADIUS, window_fits};
use crate::base::compute::LaunchGeometry;
use crate::core::{DspFloat, buffer};
use crate::resampler::fractional_delay_taps_device;

/// Snippets extracted on the device by [`execute_extract_sinc_in_vram`].
#[derive(Debug, Clone)]
pub struct VramSnippets {
    /// `[num_spikes, k_neighbors, snippet_len]` snippet tensor.
    pub snippets: cubecl::server::Handle,
    /// Primary channel per extracted spike (`u32`, `len == num_spikes`).
    pub primary_channels: cubecl::server::Handle,
    /// The same primary channels on the host.
    pub primaries: Vec<u32>,
    /// Indices into the input `events` of the extracted events, in tensor order.
    pub kept: Vec<usize>,
    /// Events skipped because their window leaves the trace or their channel is invalid.
    pub dropped: usize,
}

impl VramSnippets {
    pub fn num_spikes(&self) -> usize {
        self.kept.len()
    }
}

/// Extracts realigned snippets of `events` (`(channel, sample)`: the trough of each, on the channel
/// it is largest on) from the filtered trace on the device (`[channels, samples]` of `F`) into a
/// `[events, k_neighbors, pre + post]` device tensor: rows on the channels of the event channel's
/// row of `neighbour_handle` (`[channels, k_neighbors]` `u32`).
///
/// Events whose window plus [`super::extraction_margin`] leaves the trace are skipped
/// (reported in [`VramSnippets::dropped`]). Returns `None` when nothing is extracted.
#[allow(clippy::too_many_arguments)]
pub fn execute_extract_sinc_in_vram<F: DspFloat>(
    client: &Client,
    trace_handle: &cubecl::server::Handle,
    neighbour_handle: &cubecl::server::Handle,
    channels: usize,
    samples: usize,
    events: &[(usize, u64)],
    k_neighbors: usize,
    pre_samples: usize,
    post_samples: usize,
    apply_sinc_shift: bool,
) -> Option<VramSnippets> {
    let snippet_len = pre_samples + post_samples;
    if snippet_len == 0 {
        return None;
    }

    let kept: Vec<usize> = events
        .iter()
        .enumerate()
        .filter(|(_, (channel, sample))| {
            *channel < channels && window_fits(*sample as usize, samples, pre_samples, post_samples, apply_sinc_shift)
        })
        .map(|(i, _)| i)
        .collect();
    let dropped = events.len() - kept.len();
    let num_spikes = kept.len();
    if num_spikes == 0 {
        return None;
    }

    let primary_channels: Vec<u32> = kept.iter().map(|&i| events[i].0 as u32).collect();
    let center_samples: Vec<u32> = kept.iter().map(|&i| events[i].1 as u32).collect();
    let prim_handle = buffer::upload(client, &primary_channels);
    let center_handle = buffer::upload(client, &center_samples);
    let total = num_spikes * k_neighbors * snippet_len;
    let out_snippets_handle = buffer::empty::<F>(client, total);

    // SAFETY (all launches): handles hold the lengths passed — the trace `channels · samples`,
    // the KNN table `channels · k_neighbors`, per-spike arrays `num_spikes`, taps
    // `num_spikes · (2·radius + 1)`, the output `total`
    let taps = if apply_sinc_shift {
        let shifts = buffer::empty::<F>(client, num_spikes);
        let per_spike = LaunchGeometry::elementwise(client, num_spikes);
        unsafe {
            trough_shift_kernel::launch::<F>(
                client,
                per_spike.cube_count,
                per_spike.cube_dim,
                BufferArg::from_raw_parts(trace_handle.clone(), channels * samples),
                BufferArg::from_raw_parts(prim_handle.clone(), num_spikes),
                BufferArg::from_raw_parts(center_handle.clone(), num_spikes),
                BufferArg::from_raw_parts(shifts.clone(), num_spikes),
                samples as u32,
                num_spikes as u32,
            );
        }
        fractional_delay_taps_device::<F>(client, &shifts, num_spikes, SINC_KERNEL_RADIUS)
    } else {
        buffer::empty::<F>(client, 1)
    };
    let tap_len = if apply_sinc_shift { num_spikes * (2 * SINC_KERNEL_RADIUS + 1) } else { 1 };

    let geom = LaunchGeometry::elementwise(client, total);
    unsafe {
        extract_snippets_kernel::launch::<F>(
            client,
            geom.cube_count,
            geom.cube_dim,
            BufferArg::from_raw_parts(trace_handle.clone(), channels * samples),
            BufferArg::from_raw_parts(neighbour_handle.clone(), channels * k_neighbors),
            BufferArg::from_raw_parts(prim_handle.clone(), num_spikes),
            BufferArg::from_raw_parts(center_handle, num_spikes),
            BufferArg::from_raw_parts(taps, tap_len),
            BufferArg::from_raw_parts(out_snippets_handle.clone(), total),
            samples as u32,
            num_spikes as u32,
            k_neighbors as u32,
            pre_samples as u32,
            snippet_len as u32,
            u32::from(apply_sinc_shift),
            SINC_KERNEL_RADIUS as u32,
        );
    }

    Some(VramSnippets {
        snippets: out_snippets_handle,
        primary_channels: prim_handle,
        primaries: primary_channels,
        kept,
        dropped,
    })
}

/// Masked snippets of events on the device: event `j` at local sample `samples[j]` on
/// `event_channels[j]`, its window `samples[j] − n_before ..+ width` on the channels of its row of
/// `table` (`[channels, max_neighbours]`, padded with [`crate::linalg::NO_CHANNEL`]; a padding
/// slot gives 0), as a `[events, width, max_neighbours]` device buffer of `f32`. MountainSort 5's
/// masked snippets and SpikeInterface's peak waveforms are this gather.
///
/// # Panics
///
/// If the arrays differ in length, or a window leaves the trace.
#[allow(clippy::too_many_arguments)]
pub fn execute_gather_masked(
    client: &Client,
    trace: &cubecl::server::Handle,
    channels: usize,
    n_samples: usize,
    samples: &[u32],
    event_channels: &[u32],
    table: &[u32],
    max_neighbours: usize,
    n_before: usize,
    width: usize,
) -> cubecl::server::Handle {
    assert_eq!(samples.len(), event_channels.len(), "one channel per event");
    assert!(
        samples.iter().all(|&t| t as usize >= n_before && t as usize + width - n_before <= n_samples),
        "snippet windows must lie inside the trace"
    );
    let n = samples.len();
    let total = n * width * max_neighbours;
    let out = buffer::empty::<f32>(client, total.max(1));
    if total == 0 {
        return out;
    }
    let geom = LaunchGeometry::elementwise(client, total);
    // SAFETY: `trace` holds `channels · n_samples`, the event arrays `n`, `table` its length, `out`
    // `total`; every window lies inside the trace (checked above)
    unsafe {
        gather_masked_kernel::launch::<f32>(
            client,
            geom.cube_count,
            geom.cube_dim,
            BufferArg::from_raw_parts(trace.clone(), channels * n_samples),
            BufferArg::from_raw_parts(buffer::upload(client, samples), n),
            BufferArg::from_raw_parts(buffer::upload(client, event_channels), n),
            BufferArg::from_raw_parts(buffer::upload(client, table), table.len()),
            BufferArg::from_raw_parts(out.clone(), total),
            total as u32,
            n_samples as u32,
            width as u32,
            max_neighbours as u32,
            n_before as u32,
        );
    }
    out
}
