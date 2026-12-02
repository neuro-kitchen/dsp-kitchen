//! Greedy matching pursuit with bounded amplitudes on a dictionary of multi-channel atoms.
//!
//! Decomposes a `[channels, samples]` signal into shifted, scaled copies of a few atoms: every
//! pass scores all starts × atoms against the residual, fits an amplitude in `[min, max]`, keeps the
//! starts whose energy reduction is a local maximum above a floor (no larger one within an atom
//! length, so a pass's picks never overlap) and subtracts them. Overlapping copies are resolved by
//! later passes; earlier picks are not re-fitted (not *orthogonal* matching pursuit). Spike sorting
//! uses it to match unit templates (dspk-synapse's `MatchingPursuitMatcher`).

use cubecl::prelude::*;

use super::kernels::matching_pursuit::{
    mp_gather_picks_kernel, mp_score_kernel, mp_score_rows_kernel, mp_subtract_kernel,
};
use super::{MatrixView, matmul};
use crate::base::compute::LaunchGeometry;
use crate::core::buffer;
use crate::math::parabolic_vertex_offset;
use crate::peaks::{DistanceRule, Polarity, find_peak_candidates, select_by_distance};

/// Atom energy floor so an all-zero atom divides safely.
const MIN_ATOM_ENERGY: f32 = 1e-8;

/// One atom of the dictionary: rows of `len` samples, row `r` compared with signal channel
/// `channels[r]` (`rows` is `[channels.len(), len]`). Rows on channels outside the signal are
/// ignored.
#[derive(Debug, Clone, Copy)]
pub struct Atom<'a> {
    pub channels: &'a [usize],
    pub rows: &'a [f32],
}

/// Amplitude range an atom may be fitted with, the energy reduction a match must explain (in the
/// signal's units squared) and the number of passes.
#[derive(Debug, Clone, Copy)]
pub struct MatchingPursuitOptions {
    pub min_scale: f32,
    pub max_scale: f32,
    pub min_explained_energy: f32,
    pub max_passes: usize,
}

/// A match: atom `atom` starts at sample `start` (plus `subsample_lag`, from the reductions
/// around the pick), scaled by `scale`; `score` is the square root of the energy it explains.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Match {
    pub atom: usize,
    pub start: usize,
    pub subsample_lag: f32,
    pub scale: f32,
    pub score: f32,
}

/// How a pass scores every start against every atom.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MpScore {
    /// One unit per start, looping over every atom row and sample.
    PerStart,
    /// Per block of starts, one batched matmul: each channel's windows (gathered from the residual,
    /// im2col) by the atom rows on that channel; then one unit per start sums the rows.
    Matmul,
}

/// Bytes of products a [`MpScore::Matmul`] block may hold.
const MATMUL_BLOCK_BYTES: usize = 256 << 20;

/// Matches `atoms` (all of length `len`) against `data` (`[channels, samples]`, channel-major) on
/// `client`'s runtime; the matches sorted by start. Only the picks are downloaded.
pub fn matching_pursuit(
    client: &Client,
    data: &[f32],
    channels: usize,
    samples: usize,
    atoms: &[Atom<'_>],
    len: usize,
    options: &MatchingPursuitOptions,
) -> Vec<Match> {
    matching_pursuit_with(client, data, channels, samples, atoms, len, options, MpScore::PerStart)
}

/// [`matching_pursuit`] scoring by `score`; for benchmarks and tests.
#[allow(clippy::too_many_arguments)]
pub fn matching_pursuit_with(
    client: &Client,
    data: &[f32],
    channels: usize,
    samples: usize,
    atoms: &[Atom<'_>],
    len: usize,
    options: &MatchingPursuitOptions,
    score: MpScore,
) -> Vec<Match> {
    assert_eq!(data.len(), channels * samples);
    if atoms.is_empty() || channels == 0 || samples == 0 || len == 0 || samples <= len {
        return Vec::new();
    }

    // Atom rows on channels inside the signal, flattened per atom
    let mut row_offsets = vec![0u32];
    let mut row_channels = Vec::new();
    let mut row_data = Vec::new();
    let mut energies = Vec::with_capacity(atoms.len());
    for atom in atoms {
        assert_eq!(atom.rows.len(), atom.channels.len() * len, "an atom's rows are [channels, len]");
        let mut energy = 0.0f32;
        for (r, &c) in atom.channels.iter().enumerate().filter(|(_, c)| **c < channels) {
            let row = &atom.rows[r * len..(r + 1) * len];
            row_channels.push(c as u32);
            row_data.extend_from_slice(row);
            energy += row.iter().map(|v| v * v).sum::<f32>();
        }
        row_offsets.push(row_channels.len() as u32);
        energies.push(energy.max(MIN_ATOM_ENERGY));
    }
    let max_rows = row_offsets.windows(2).map(|w| w[1] - w[0]).max().unwrap_or(0) as usize;
    if max_rows == 0 {
        return Vec::new();
    }
    let num_atoms = atoms.len();
    let valid_starts = samples - len;

    let residual = buffer::upload(client, data);
    let offsets_h = buffer::upload(client, &row_offsets);
    let channels_h = buffer::upload(client, &row_channels);
    let data_h = buffer::upload(client, &row_data);
    let energies_h = buffer::upload(client, &energies);
    let unit_h = buffer::empty::<u32>(client, valid_starts);
    let scale_h = buffer::empty::<f32>(client, valid_starts);
    let gain_h = buffer::empty::<f32>(client, valid_starts);
    let min_gain_h = buffer::upload(client, &[options.min_explained_energy]);
    let rows_len = row_channels.len();

    // MpScore::Matmul: each row's slot among the rows on its channel, the rows as
    // `[channels, len, rmax]` (zeros past a channel's rows), and the block of starts per matmul (a
    // multiple of 64 so every block's offset binds on wgpu)
    let mut per_channel = vec![0u32; channels];
    let row_slots: Vec<u32> = row_channels
        .iter()
        .map(|&c| {
            let slot = per_channel[c as usize];
            per_channel[c as usize] += 1;
            slot
        })
        .collect();
    let rmax = per_channel.iter().copied().max().unwrap_or(0).max(1) as usize;
    let mm = (score == MpScore::Matmul).then(|| {
        let mut rhs = vec![0.0f32; channels * len * rmax];
        for (k, (&c, &slot)) in row_channels.iter().zip(&row_slots).enumerate() {
            for i in 0..len {
                rhs[(c as usize * len + i) * rmax + slot as usize] = row_data[k * len + i];
            }
        }
        let block = (MATMUL_BLOCK_BYTES / 4 / (channels * (rmax + len))).max(64) / 64 * 64;
        let block = block.min(valid_starts.div_ceil(64) * 64);
        let prods = buffer::empty::<f32>(client, channels * block * rmax);
        (buffer::upload(client, &rhs), buffer::upload(client, &row_slots), block, prods)
    });

    let mut matched = Vec::new();
    for _pass in 0..options.max_passes.max(1) {
        if let Some((rhs, slots, block, prods)) = &mm {
            let rhs_view = MatrixView::batched_row_major(rhs, channels * len * rmax, channels, len, rmax);
            for s0 in (0..valid_starts).step_by(*block) {
                let chunk = (*block).min(valid_starts - s0);
                // Each channel's windows `[chunk, len]` at starts `s0..` (rows step by one sample),
                // copied contiguous: the matmul routines take no overlapping strides (im2col)
                let windows =
                    MatrixView::strided(&residual, channels * samples, s0, [channels, chunk, len], [samples, 1, 1])
                        .contiguous::<f32>(client);
                matmul::<f32>(client, &windows, &rhs_view, prods, channels * block * rmax);
                let geom = LaunchGeometry::elementwise(client, chunk);
                // SAFETY: `prods` holds `[channels, chunk, rmax]`; the outputs `valid_starts`
                unsafe {
                    mp_score_rows_kernel::launch(
                        client,
                        geom.cube_count,
                        geom.cube_dim,
                        BufferArg::from_raw_parts(prods.clone(), channels * block * rmax),
                        BufferArg::from_raw_parts(offsets_h.clone(), num_atoms + 1),
                        BufferArg::from_raw_parts(channels_h.clone(), rows_len),
                        BufferArg::from_raw_parts(slots.clone(), rows_len),
                        BufferArg::from_raw_parts(energies_h.clone(), num_atoms),
                        BufferArg::from_raw_parts(unit_h.clone(), valid_starts),
                        BufferArg::from_raw_parts(scale_h.clone(), valid_starts),
                        BufferArg::from_raw_parts(gain_h.clone(), valid_starts),
                        s0 as u32,
                        chunk as u32,
                        num_atoms as u32,
                        rmax as u32,
                        options.min_scale,
                        options.max_scale,
                    );
                }
            }
        } else {
            let geom = LaunchGeometry::elementwise(client, valid_starts);
            unsafe {
                mp_score_kernel::launch(
                    client,
                    geom.cube_count,
                    geom.cube_dim,
                    BufferArg::from_raw_parts(residual.clone(), channels * samples),
                    BufferArg::from_raw_parts(offsets_h.clone(), num_atoms + 1),
                    BufferArg::from_raw_parts(channels_h.clone(), rows_len),
                    BufferArg::from_raw_parts(data_h.clone(), rows_len * len),
                    BufferArg::from_raw_parts(energies_h.clone(), num_atoms),
                    BufferArg::from_raw_parts(unit_h.clone(), valid_starts),
                    BufferArg::from_raw_parts(scale_h.clone(), valid_starts),
                    BufferArg::from_raw_parts(gain_h.clone(), valid_starts),
                    samples as u32,
                    valid_starts as u32,
                    num_atoms as u32,
                    len as u32,
                    options.min_scale,
                    options.max_scale,
                );
            }
        }
        // Local maxima of the energy reduction above the floor, found and compacted on the device
        let candidates = find_peak_candidates::<f32>(
            client,
            &gain_h,
            &min_gain_h,
            1,
            valid_starts,
            0..valid_starts,
            Polarity::Positive,
        );
        let (starts, gains) = candidates.channel(0);
        if starts.is_empty() {
            break;
        }
        // A start stays unless a larger reduction lies within an atom length: picks of one pass
        // never overlap, so the subtract kernel never races
        let positions: Vec<usize> = starts.iter().map(|&s| s as usize).collect();
        let keep = select_by_distance(&positions, gains, len, DistanceRule::LocallyExclusive);
        let kept: Vec<usize> = (0..positions.len()).filter(|&i| keep[i]).collect();
        let pick_starts: Vec<u32> = kept.iter().map(|&i| starts[i]).collect();
        let picks = pick_starts.len();

        let starts_h = buffer::upload(client, &pick_starts);
        let units_out = buffer::empty::<u32>(client, picks);
        let scales_out = buffer::empty::<f32>(client, picks);
        let prev_out = buffer::empty::<f32>(client, picks);
        let next_out = buffer::empty::<f32>(client, picks);
        let per_pick = LaunchGeometry::elementwise(client, picks);
        unsafe {
            mp_gather_picks_kernel::launch(
                client,
                per_pick.cube_count,
                per_pick.cube_dim,
                BufferArg::from_raw_parts(unit_h.clone(), valid_starts),
                BufferArg::from_raw_parts(scale_h.clone(), valid_starts),
                BufferArg::from_raw_parts(gain_h.clone(), valid_starts),
                BufferArg::from_raw_parts(starts_h.clone(), picks),
                BufferArg::from_raw_parts(units_out.clone(), picks),
                BufferArg::from_raw_parts(scales_out.clone(), picks),
                BufferArg::from_raw_parts(prev_out.clone(), picks),
                BufferArg::from_raw_parts(next_out.clone(), picks),
                picks as u32,
            );
        }
        let pick_atoms = buffer::download::<u32>(client, units_out);
        let pick_scales = buffer::download::<f32>(client, scales_out);
        let gain_prev = buffer::download::<f32>(client, prev_out);
        let gain_next = buffer::download::<f32>(client, next_out);
        for (n, &i) in kept.iter().enumerate() {
            let g = gains[i];
            matched.push(Match {
                atom: pick_atoms[n] as usize,
                start: starts[i] as usize,
                subsample_lag: parabolic_vertex_offset(gain_prev[n], g, gain_next[n]),
                scale: pick_scales[n],
                score: g.sqrt(),
            });
        }

        let geom = LaunchGeometry::elementwise(client, picks * max_rows * len);
        unsafe {
            mp_subtract_kernel::launch(
                client,
                geom.cube_count,
                geom.cube_dim,
                BufferArg::from_raw_parts(residual.clone(), channels * samples),
                BufferArg::from_raw_parts(offsets_h.clone(), num_atoms + 1),
                BufferArg::from_raw_parts(channels_h.clone(), rows_len),
                BufferArg::from_raw_parts(data_h.clone(), rows_len * len),
                BufferArg::from_raw_parts(buffer::upload(client, &pick_atoms), picks),
                BufferArg::from_raw_parts(starts_h, picks),
                BufferArg::from_raw_parts(buffer::upload(client, &pick_scales), picks),
                samples as u32,
                picks as u32,
                max_rows as u32,
                len as u32,
            );
        }
    }

    matched.sort_by_key(|m| m.start);
    matched
}
