//! Device kernels of Kilosort4 universal-template detection (see `detect.rs` for the steps).
//! Shapes: data `[channels, samples]`; templates `[n_templates, nt]`; per-centre channel table
//! `iC[c, centre]` (`[n_chans, n_centres]`); weights `[n_sizes, n_chans, n_centres]`; neighbour
//! table `iC2[j, centre]` (`[n_neighbours, n_centres]`).

use cubecl::prelude::*;
use dspk_ops::base::compute::{channel_position, element_position, sample_position};

/// `B[ch, k, t] = Σ_j x[ch, t − nt/2 + j] · w[k, j]` (zero outside the row), summed over `j` in
/// order: every channel correlated with every template, a filter bank. One unit per `(ch, t)`
/// ([`fn@sample_position`], [`fn@channel_position`]) computing all `n_templates` outputs.
///
/// A cube shares its `tile_x` samples (plus `nt − 1` of context) of its `tile_y` channels and the
/// `[n_templates, nt]` templates through shared memory, loaded once; each sample read from the
/// tile then serves every template from registers. `tile_x` / `tile_y` are the cube's size.
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
pub fn correlate_templates_kernel<F: Float>(
    x: &[F],
    templates: &[F],
    b: &mut [F],
    channels: u32,
    samples: u32,
    #[comptime] n_templates: u32,
    #[comptime] nt: u32,
    #[comptime] tile_x: u32,
    #[comptime] tile_y: u32,
) {
    let span = comptime!(tile_x + nt - 1);
    let half = comptime!(nt / 2);
    let mut xs = Shared::<[F]>::new_slice(comptime!((span * tile_y) as usize));
    let mut ws = Shared::<[F]>::new_slice(comptime!((n_templates * nt) as usize));
    let t = sample_position();
    let ch = channel_position();
    let t0 = t - UNIT_POS_X;

    // Templates, loaded by the cube's units together
    let unit = UNIT_POS_Y * tile_x + UNIT_POS_X;
    let mut i = unit;
    while i < comptime!(n_templates * nt) {
        ws[i as usize] = templates[i as usize];
        i += comptime!(tile_x * tile_y);
    }
    // This unit's channel row: samples t0 − half + k for k < span, zero outside the row
    let row = UNIT_POS_Y * span;
    let mut k = UNIT_POS_X;
    while k < span {
        let mut v = F::new(0.0f32);
        let pos = t0 + k;
        if ch < channels && pos >= half && pos - half < samples {
            v = x[(ch * samples + pos - half) as usize];
        }
        xs[(row + k) as usize] = v;
        k += tile_x;
    }
    sync_cube();

    if ch < channels && t < samples {
        let mut acc = Array::<F>::new(comptime!(n_templates as usize));
        #[unroll]
        for tk in 0..n_templates {
            acc[tk as usize] = F::new(0.0f32);
        }
        let mut j = 0u32;
        while j < nt {
            let xv = xs[(row + UNIT_POS_X + j) as usize];
            #[unroll]
            for tk in 0..n_templates {
                acc[tk as usize] += xv * ws[(tk * nt + j) as usize];
            }
            j += 1u32;
        }
        #[unroll]
        for tk in 0..n_templates {
            b[((ch * n_templates + tk) * samples + t) as usize] = acc[tk as usize];
        }
    }
}

/// `As[centre, t] = max_{s,k} |Σ_c w[s, c, centre] · B[iC[c, centre], k, t]|`, and in `arg` the
/// signed `1 + s · n_templates + k` of the maximum (sign of the response; the first maximum in
/// `(s, k)` order). One unit per `(centre, t)`.
///
/// The cube's `tile_y` rows collaboratively stage their centres' `iC` and `weights` tables into
/// shared memory (`ic_s`, `w_s`), eliminating per-thread `chan` and `resp` local arrays while
/// preserving exact `c = 0, 1, …` summation order and lexicographical `(s, k)` tie-breaking.
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
pub fn centre_response_kernel<F: Float>(
    b: &[F],
    weights: &[F],
    ic: &[u32],
    a_s: &mut [F],
    arg: &mut [i32],
    samples: u32,
    n_centres: u32,
    #[comptime] n_chans: u32,
    #[comptime] n_sizes: u32,
    #[comptime] n_templates: u32,
    #[comptime] tile_x: u32,
    #[comptime] tile_y: u32,
) {
    let mut ic_s = Shared::<[u32]>::new_slice(comptime!((tile_y * n_chans) as usize));
    let mut w_s = Shared::<[F]>::new_slice(comptime!((tile_y * n_sizes * n_chans) as usize));
    let c0 = CUBE_POS_Y * tile_y;
    let unit = UNIT_POS_Y * tile_x + UNIT_POS_X;
    let total_units = comptime!(tile_x * tile_y);

    let mut idx_ic = unit;
    while idx_ic < comptime!(tile_y * n_chans) {
        let local_y = idx_ic / n_chans;
        let c = idx_ic - local_y * n_chans;
        let g_centre = c0 + local_y;
        let mut ch_val = 0u32;
        if g_centre < n_centres {
            ch_val = ic[(c * n_centres + g_centre) as usize];
        }
        ic_s[idx_ic as usize] = ch_val;
        idx_ic += total_units;
    }

    let size_chans = comptime!(n_sizes * n_chans);
    let mut idx_w = unit;
    while idx_w < comptime!(tile_y * n_sizes * n_chans) {
        let local_y = idx_w / size_chans;
        let rem = idx_w - local_y * size_chans;
        let s = rem / n_chans;
        let c = rem - s * n_chans;
        let g_centre = c0 + local_y;
        let mut w_val = F::new(0.0f32);
        if g_centre < n_centres {
            w_val = weights[((s * n_chans + c) * n_centres + g_centre) as usize];
        }
        w_s[idx_w as usize] = w_val;
        idx_w += total_units;
    }
    sync_cube();

    let t = sample_position();
    let centre = channel_position();
    if centre < n_centres && t < samples {
        let ic_base = UNIT_POS_Y * n_chans;
        let w_base = UNIT_POS_Y * size_chans;
        let mut best = F::new(-1.0f32);
        let mut best_arg = 0i32;
        let mut best_s = 0xffff_ffffu32;
        #[unroll]
        for k in 0..n_templates {
            let mut bv = Array::<F>::new(comptime!(n_chans as usize));
            #[unroll]
            for c in 0..n_chans {
                let ch = ic_s[(ic_base + c) as usize];
                bv[c as usize] = b[((ch * n_templates + k) * samples + t) as usize];
            }
            #[unroll]
            for s in 0..n_sizes {
                let mut acc = F::new(0.0f32);
                #[unroll]
                for c in 0..n_chans {
                    acc += w_s[(w_base + s * n_chans + c) as usize] * bv[c as usize];
                }
                let mag = F::abs(acc);
                let mut better = mag > best;
                if mag == best && s < best_s {
                    better = true;
                }
                if better {
                    best = mag;
                    best_s = s;
                    let id = i32::cast_from(1u32 + s * n_templates + k);
                    best_arg = id;
                    if acc < F::new(0.0f32) {
                        best_arg = 0i32 - id;
                    }
                }
            }
        }
        a_s[(centre * samples + t) as usize] = best;
        arg[(centre * samples + t) as usize] = best_arg;
    }
}

/// `Amax[centre, t] = max_j As[iC2[j, centre], t]`, zero in the first / last `nt` samples.
///
/// Neighbouring centres share most of their neighbours, so the centres are taken in blocks of
/// `tile_y` (one cube per block × `tile_x` samples): the cube loads the **union** of its block's
/// neighbour rows (`union_rows[block, ..union_len[block]]`, at most `u_max`) for its samples into
/// shared memory once, and each unit takes its maximum there through `local_nb[j, centre]` (the
/// neighbour's position in its block's union). A maximum does not depend on order: the result is
/// exactly the gather over `iC2`, with a few global reads per output instead of `n_neighbours`.
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
pub fn neighbour_max_kernel<F: Float>(
    a_s: &[F],
    union_rows: &[u32],
    union_len: &[u32],
    local_nb: &[u32],
    a_max: &mut [F],
    samples: u32,
    n_centres: u32,
    n_neighbours: u32,
    nt: u32,
    #[comptime] tile_x: u32,
    #[comptime] tile_y: u32,
    #[comptime] u_max: u32,
) {
    let block = CUBE_POS_Y;
    let t = CUBE_POS_X * tile_x + UNIT_POS_X;
    let centre = block * tile_y + UNIT_POS_Y;
    let mut rows = Shared::<[F]>::new_slice(comptime!((u_max * tile_x) as usize));
    let count = union_len[block as usize];
    let mut r = UNIT_POS_Y;
    while r < count {
        let mut v = F::new(0.0f32);
        if t < samples {
            v = a_s[(union_rows[(block * u_max + r) as usize] * samples + t) as usize];
        }
        rows[(r * tile_x + UNIT_POS_X) as usize] = v;
        r += tile_y;
    }
    sync_cube();
    if centre < n_centres && t < samples {
        let mut m = F::new(0.0f32);
        if t >= nt && t + nt < samples {
            let mut j = 0u32;
            while j < n_neighbours {
                let local = local_nb[(j * n_centres + centre) as usize];
                m = F::max(m, rows[(local * tile_x + UNIT_POS_X) as usize]);
                j += 1u32;
            }
        }
        a_max[(centre * samples + t) as usize] = m;
    }
}

/// `score[centre, t] = As[centre, t]` where it equals the maximum of `Amax[centre, ·]` over
/// `t ± pool` (a local maximum over neighbouring centres and time), else 0. One unit per
/// `(centre, t)`.
#[cube(launch)]
pub fn local_peak_score_kernel<F: Float>(
    a_s: &[F],
    a_max: &[F],
    score: &mut [F],
    samples: u32,
    n_centres: u32,
    pool: u32,
) {
    let t = sample_position();
    let centre = channel_position();
    if centre < n_centres && t < samples {
        let row = centre * samples;
        let mut pooled = F::new(0.0f32);
        let mut u = 0u32;
        if t >= pool {
            u = t - pool;
        }
        let mut end = t + pool;
        if end >= samples {
            end = samples - 1u32;
        }
        while u <= end {
            pooled = F::max(pooled, a_max[(row + u) as usize]);
            u += 1u32;
        }
        let v = a_s[(row + t) as usize];
        let mut out = F::new(0.0f32);
        if v == pooled && v > F::new(0.0f32) {
            out = v;
        }
        score[(row + t) as usize] = out;
    }
}

/// Fused spatial-neighbour maximum and temporal peak pooling: stages the block's neighbour union
/// (`u_max × (tile_x + 2·pool)`) into shared memory, computes `Amax` into a shared tile
/// (`tile_y × span_x`), and immediately pools `t ± pool` to write `score[centre, t]`,
/// eliminating the global `a_max` intermediate buffer.
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
pub fn neighbour_max_score_kernel<F: Float>(
    a_s: &[F],
    union_rows: &[u32],
    union_len: &[u32],
    local_nb: &[u32],
    score: &mut [F],
    samples: u32,
    n_centres: u32,
    n_neighbours: u32,
    nt: u32,
    pool: u32,
    #[comptime] tile_x: u32,
    #[comptime] tile_y: u32,
    #[comptime] u_max: u32,
    #[comptime] span_x: u32,
) {
    let block = CUBE_POS_Y;
    let t_base = CUBE_POS_X * tile_x;
    let mut rows = Shared::<[F]>::new_slice(comptime!((u_max * span_x) as usize));
    let mut amax = Shared::<[F]>::new_slice(comptime!((tile_y * span_x) as usize));
    let count = union_len[block as usize];
    let mut r = UNIT_POS_Y;
    while r < count {
        let row_src = union_rows[(block * u_max + r) as usize] * samples;
        let mut dx = UNIT_POS_X;
        while dx < span_x {
            let mut v = F::new(0.0f32);
            if t_base + dx >= pool && t_base + dx < pool + samples {
                let u = t_base + dx - pool;
                if u >= nt && u + nt < samples {
                    v = a_s[(row_src + u) as usize];
                }
            }
            rows[(r * span_x + dx) as usize] = v;
            dx += tile_x;
        }
        r += tile_y;
    }
    sync_cube();
    let centre = block * tile_y + UNIT_POS_Y;
    let mut dx = UNIT_POS_X;
    while dx < span_x {
        let mut m = F::new(0.0f32);
        if centre < n_centres && t_base + dx >= pool && t_base + dx < pool + samples {
            let u = t_base + dx - pool;
            if u >= nt && u + nt < samples {
                let mut j = 0u32;
                while j < n_neighbours {
                    let local = local_nb[(j * n_centres + centre) as usize];
                    m = F::max(m, rows[(local * span_x + dx) as usize]);
                    j += 1u32;
                }
            }
        }
        amax[(UNIT_POS_Y * span_x + dx) as usize] = m;
        dx += tile_x;
    }
    sync_cube();
    let t = t_base + UNIT_POS_X;
    if centre < n_centres && t < samples {
        let base = UNIT_POS_Y * span_x + UNIT_POS_X;
        let window = 2u32 * pool + 1u32;
        let mut pooled = F::new(0.0f32);
        let mut d = 0u32;
        while d < window {
            pooled = F::max(pooled, amax[(base + d) as usize]);
            d += 1u32;
        }
        let idx = (centre * samples + t) as usize;
        let v = a_s[idx];
        let mut out = F::new(0.0f32);
        if v == pooled && v > F::new(0.0f32) {
            out = v;
        }
        score[idx] = out;
    }
}

/// Template index encoded by signed `arg`: `(|a| − 1) mod n_templates`.
#[cube]
fn decode_picked_template(a: i32, n_templates: u32) -> u32 {
    let mut magnitude = u32::cast_from(a);
    if a < 0i32 {
        magnitude = u32::cast_from(-a);
    }
    let mut template = 0u32;
    if magnitude > 0u32 {
        template = (magnitude - 1u32) % n_templates;
    }
    template
}

/// Per spike `i` (centre `centres[i]`, sample `times[i]`) and centre channel `c`: the signed
/// arg-max `picked[i] = arg[centre, t]` (written by `c = 0`), the template it encodes
/// (`(|a| − 1) mod n_templates`), features `feat[i, c, p] = Σ_j x[iC[c, centre], t − nt/2 + j] ·
/// wpca[p, j]` and the template response `amp[i, c] = B[iC[c, centre], template, t]`. One unit per
/// `(i, c)`; the spikes come straight from the device candidate lists.
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
pub fn spike_features_kernel<F: Float>(
    x: &[F],
    b: &[F],
    wpca: &[F],
    ic: &[u32],
    arg: &[i32],
    centres: &[u32],
    times: &[u32],
    picked: &mut [i32],
    feat: &mut [F],
    amp: &mut [F],
    samples: u32,
    n_templates: u32,
    n_centres: u32,
    n_chans: u32,
    n_pcs: u32,
    nt: u32,
    n_spikes: u32,
) {
    let unit = element_position() as u32;
    if unit < n_spikes * n_chans {
        let i = unit / n_chans;
        let c = unit - i * n_chans;
        let centre = centres[i as usize];
        let t = times[i as usize];
        let a = arg[(centre * samples + t) as usize];
        if c == 0u32 {
            picked[i as usize] = a;
        }
        let template = decode_picked_template(a, n_templates);
        let ch = ic[(c * n_centres + centre) as usize];
        let half = nt / 2u32;
        let mut p = 0u32;
        while p < n_pcs {
            let mut acc = F::new(0.0f32);
            let mut j = 0u32;
            while j < nt {
                if t + j >= half && t + j - half < samples {
                    acc += x[(ch * samples + t + j - half) as usize] * wpca[(p * nt + j) as usize];
                }
                j += 1u32;
            }
            feat[((i * n_chans + c) * n_pcs + p) as usize] = acc;
            p += 1u32;
        }
        amp[(i * n_chans + c) as usize] = b[((ch * n_templates + template) * samples + t) as usize];
    }
}

/// Amplitude-only variant of [`spike_features_kernel`] for the drift estimation pass: skips reading
/// `x`/`wpca` and computing `feat`, writing only `picked` and `amp`.
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
pub fn spike_amplitudes_kernel<F: Float>(
    b: &[F],
    ic: &[u32],
    arg: &[i32],
    centres: &[u32],
    times: &[u32],
    picked: &mut [i32],
    amp: &mut [F],
    samples: u32,
    n_templates: u32,
    n_centres: u32,
    n_chans: u32,
    n_spikes: u32,
) {
    let unit = element_position() as u32;
    if unit < n_spikes * n_chans {
        let i = unit / n_chans;
        let c = unit - i * n_chans;
        let centre = centres[i as usize];
        let t = times[i as usize];
        let a = arg[(centre * samples + t) as usize];
        if c == 0u32 {
            picked[i as usize] = a;
        }
        let template = decode_picked_template(a, n_templates);
        let ch = ic[(c * n_centres + centre) as usize];
        amp[(i * n_chans + c) as usize] = b[((ch * n_templates + template) * samples + t) as usize];
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dspk_ops::base::compute::{ComputeTarget, LaunchGeometry};
    use dspk_ops::core::buffer;

    /// `correlate_templates_kernel` against the host in `f64` (edges zero-padded), odd sizes.
    #[test]
    fn correlate_templates_matches_host() {
        let Ok(target) = ComputeTarget::from_env() else { return };
        let client = target.client().expect("client");
        let (channels, samples, n_templates, nt) = (5usize, 301usize, 3usize, 21usize);
        let mut state = 0x2468_ace1u32;
        let mut next = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) as f32 / (1u32 << 24) as f32 - 0.5
        };
        let x: Vec<f32> = (0..channels * samples).map(|_| next()).collect();
        let w: Vec<f32> = (0..n_templates * nt).map(|_| next()).collect();
        let out = buffer::empty::<f32>(&client, channels * n_templates * samples);
        let geom = LaunchGeometry::channels_samples(&client, channels, samples);
        unsafe {
            correlate_templates_kernel::launch::<f32>(
                &client,
                geom.cube_count,
                geom.cube_dim.clone(),
                BufferArg::from_raw_parts(buffer::upload(&client, &x), x.len()),
                BufferArg::from_raw_parts(buffer::upload(&client, &w), w.len()),
                BufferArg::from_raw_parts(out.clone(), channels * n_templates * samples),
                channels as u32,
                samples as u32,
                n_templates as u32,
                nt as u32,
                geom.cube_dim.x,
                geom.cube_dim.y,
            );
        }
        let got = buffer::download::<f32>(&client, out);
        let half = nt / 2;
        for ch in 0..channels {
            for k in 0..n_templates {
                for t in 0..samples {
                    let want: f64 = (0..nt)
                        .filter(|&j| t + j >= half && t + j - half < samples)
                        .map(|j| x[ch * samples + t + j - half] as f64 * w[k * nt + j] as f64)
                        .sum();
                    let g = got[(ch * n_templates + k) * samples + t] as f64;
                    assert!((g - want).abs() < 1e-5, "ch {ch} k {k} t {t}: {g} vs {want}");
                }
            }
        }
    }

    /// `centre_response_kernel` against the host in `f64`: responses and the signed arg-max.
    #[test]
    fn centre_response_matches_host() {
        let Ok(target) = ComputeTarget::from_env() else { return };
        let client = target.client().expect("client");
        let (channels, samples, n_chans, n_sizes, n_templates, n_centres) =
            (7usize, 53usize, 3usize, 2usize, 3usize, 5usize);
        let mut state = 0x1357_9bdfu32;
        let mut next = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) as f32 / (1u32 << 24) as f32 - 0.5
        };
        let b: Vec<f32> = (0..channels * n_templates * samples).map(|_| next()).collect();
        let weights: Vec<f32> = (0..n_sizes * n_chans * n_centres).map(|_| next()).collect();
        let ic: Vec<u32> = (0..n_chans * n_centres).map(|i| ((i * 5 + 1) % channels) as u32).collect();

        let (a_s, arg) =
            (buffer::empty::<f32>(&client, n_centres * samples), buffer::empty::<i32>(&client, n_centres * samples));
        let geom = LaunchGeometry::channels_samples(&client, n_centres, samples);
        unsafe {
            centre_response_kernel::launch::<f32>(
                &client,
                geom.cube_count,
                geom.cube_dim,
                BufferArg::from_raw_parts(buffer::upload(&client, &b), b.len()),
                BufferArg::from_raw_parts(buffer::upload(&client, &weights), weights.len()),
                BufferArg::from_raw_parts(buffer::upload(&client, &ic), ic.len()),
                BufferArg::from_raw_parts(a_s.clone(), n_centres * samples),
                BufferArg::from_raw_parts(arg.clone(), n_centres * samples),
                samples as u32,
                n_centres as u32,
                n_chans as u32,
                n_sizes as u32,
                n_templates as u32,
                geom.cube_dim.x,
                geom.cube_dim.y,
            );
        }
        let (got_a, got_arg) = (buffer::download::<f32>(&client, a_s), buffer::download::<i32>(&client, arg));
        for centre in 0..n_centres {
            for t in 0..samples {
                let (mut best, mut best_arg) = (-1.0f64, 0i32);
                for s in 0..n_sizes {
                    for k in 0..n_templates {
                        let acc: f64 = (0..n_chans)
                            .map(|c| {
                                let ch = ic[c * n_centres + centre] as usize;
                                weights[(s * n_chans + c) * n_centres + centre] as f64
                                    * b[(ch * n_templates + k) * samples + t] as f64
                            })
                            .sum();
                        if acc.abs() > best {
                            best = acc.abs();
                            let id = (1 + s * n_templates + k) as i32;
                            best_arg = if acc < 0.0 { -id } else { id };
                        }
                    }
                }
                let e = centre * samples + t;
                assert!((got_a[e] as f64 - best).abs() < 1e-5, "centre {centre} t {t}: {} vs {best}", got_a[e]);
                assert_eq!(got_arg[e], best_arg, "centre {centre} t {t}");
            }
        }

        // Exact ties across `(s, k)` must resolve identically in `(s, k)` order even when
        // visited in `(k, s)` order: `(k=0, s=1)` (= 1.0) vs `(k=1, s=0)` (= 1.0) must pick `(s=0, k=1)`.
        let mut b_tie = vec![0.0f32; channels * n_templates * 4];
        let mut w_tie = vec![0.0f32; n_sizes * n_chans * n_centres];
        for t in 0..4 {
            b_tie[(0 * n_templates + 0) * 4 + t] = 1.0; // ch=0, k=0
            b_tie[(1 * n_templates + 1) * 4 + t] = 2.0; // ch=1, k=1
        }
        for centre in 0..n_centres {
            w_tie[(0 * n_chans + 1) * n_centres + centre] = 0.5; // s=0, c=1
            w_tie[(1 * n_chans + 0) * n_centres + centre] = 1.0; // s=1, c=0
        }
        let mut ic_tie = vec![2u32; n_chans * n_centres];
        for centre in 0..n_centres {
            ic_tie[centre] = 0; // c=0 -> ch=0
            ic_tie[n_centres + centre] = 1; // c=1 -> ch=1
        }
        let (a_tie, arg_tie) =
            (buffer::empty::<f32>(&client, n_centres * 4), buffer::empty::<i32>(&client, n_centres * 4));
        let geom_tie = LaunchGeometry::channels_samples(&client, n_centres, 4);
        unsafe {
            centre_response_kernel::launch::<f32>(
                &client,
                geom_tie.cube_count,
                geom_tie.cube_dim,
                BufferArg::from_raw_parts(buffer::upload(&client, &b_tie), b_tie.len()),
                BufferArg::from_raw_parts(buffer::upload(&client, &w_tie), w_tie.len()),
                BufferArg::from_raw_parts(buffer::upload(&client, &ic_tie), ic_tie.len()),
                BufferArg::from_raw_parts(a_tie, n_centres * 4),
                BufferArg::from_raw_parts(arg_tie.clone(), n_centres * 4),
                4u32,
                n_centres as u32,
                n_chans as u32,
                n_sizes as u32,
                n_templates as u32,
                geom_tie.cube_dim.x,
                geom_tie.cube_dim.y,
            );
        }
        // Both (s=1, k=0) and (s=0, k=1) give 1.0; (s=0, k=1) has smaller s => id = 1 + 0*3 + 1 = 2
        assert!(buffer::download::<i32>(&client, arg_tie).into_iter().all(|v| v == 2));
    }
}
