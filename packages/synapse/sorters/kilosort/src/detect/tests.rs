use super::*;
use dspk_ops::base::compute::ComputeTarget;

/// A template waveform planted with its trough at sample `T` is reported at `T` (Kilosort4's
/// convention), not at the correlation centre `T + nt/2 − nt0min`.
#[test]
fn spikes_are_reported_at_the_trough() {
    let Ok(target) = ComputeTarget::from_env() else { return };
    let client = target.client().expect("client");
    let (channels, samples, nt, nt0min) = (16usize, 2_000usize, 61usize, 20usize);
    let ids: Vec<usize> = (0..channels).collect();
    let positions: Vec<[f32; 2]> = (0..channels).map(|c| [(c % 2) as f32 * 32.0, (c / 2) as f32 * 20.0]).collect();
    let probe = SensorLayout::from_channel_arrays("16ch", &ids, &positions, &vec![0; channels]).expect("probe");
    let centres = TemplateCentres::new(&probe, &CentreOptions::default()).expect("centres");
    // One template: a trough at nt0min (unit norm), and a PC basis of unit vectors
    let mut wtemp: Vec<f32> = (0..nt).map(|j| -(-(((j as f32 - nt0min as f32) / 4.0).powi(2))).exp()).collect();
    let norm = wtemp.iter().map(|v| v * v).sum::<f32>().sqrt();
    wtemp.iter_mut().for_each(|v| *v /= norm);
    let wpca: Vec<f32> = (0..nt).map(|j| if j == nt0min { 1.0 } else { 0.0 }).collect();
    let templates = UniversalTemplates { nt, n_pcs: 1, n_templates: 1, wpca, wtemp: wtemp.clone() };
    let trough = 1_000usize;
    let mut x = vec![0.0f32; channels * samples];
    for c in 6..10 {
        for j in 0..nt {
            x[c * samples + trough - nt0min + j] = 60.0 * wtemp[j];
        }
    }
    let spikes =
        detect_universal(&client, &buffer::upload(&client, &x), channels, samples, &centres, &templates, 9.0, nt0min)
            .expect("detect");
    assert!(!spikes.is_empty(), "the planted spike is detected");
    for s in &spikes {
        assert_eq!(s.sample, trough, "{s:?}");
    }
}

/// Exact ties at neighbouring centres (same sample) or at one centre (within the pool) keep one
/// spike; equal amplitudes at non-neighbouring centres, or unequal ones, are separate spikes.
#[test]
fn tied_peaks_keep_one_spike() {
    let channels = 8usize;
    let ids: Vec<usize> = (0..channels).collect();
    let positions: Vec<[f32; 2]> = (0..channels).map(|c| [0.0, c as f32 * 20.0]).collect();
    let probe = SensorLayout::from_channel_arrays("line", &ids, &positions, &vec![0; channels]).expect("probe");
    let opts = CentreOptions { nearest_templates: 3, ..CentreOptions::default() };
    let centres = TemplateCentres::new(&probe, &opts).expect("centres");
    let far = centres.n_centres() - 1;
    let spike = |sample: usize, centre: usize, amplitude: f32| UniversalSpike {
        sample,
        centre,
        amplitude,
        template: 0,
        size: 0,
        x_um: 0.0,
        y_um: 0.0,
        features: Vec::new(),
    };
    let out = drop_tied_peaks(
        vec![
            spike(100, 1, 20.0),
            spike(100, 0, 20.0),   // tie at neighbours: centre 0 stays
            spike(100, far, 20.0), // same value far away: a separate spike
            spike(200, 1, 20.0),
            spike(200, 2, 19.0), // unequal: both stay
            spike(300, 3, 15.0),
            spike(305, 3, 15.0), // tie in time at one centre: the earliest
        ],
        &centres,
        20,
    );
    let got: Vec<(usize, usize)> = out.iter().map(|s| (s.sample, s.centre)).collect();
    let mut want = vec![(100, 0), (100, far), (200, 1), (200, 2), (300, 3)];
    want.sort_by_key(|&(t, c)| (c, t));
    assert_eq!(got, want);
}

/// The blocked neighbour maximum equals the plain maximum over `iC2`, on real centres of a
/// two-column probe and random responses.
#[test]
fn neighbour_max_matches_host() {
    let Ok(target) = ComputeTarget::from_env() else { return };
    let client = target.client().expect("client");
    let channels = 64usize;
    let ids: Vec<usize> = (0..channels).collect();
    let positions: Vec<[f32; 2]> = (0..channels).map(|c| [(c % 2) as f32 * 32.0, (c / 2) as f32 * 20.0]).collect();
    let probe = SensorLayout::from_channel_arrays("64ch", &ids, &positions, &vec![0; channels]).expect("probe");
    let centres = TemplateCentres::new(&probe, &CentreOptions::default()).expect("centres");
    let (n_centres, samples, nt) = (centres.n_centres(), 333usize, 21usize);
    let mut state = 0x0bad_cafeu32;
    let a_s: Vec<f32> = (0..n_centres * samples)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) as f32 / (1u32 << 24) as f32
        })
        .collect();
    let tiles = NeighbourTiles::new(&client, &centres, samples, 0).expect("tiles");
    let out = buffer::empty::<f32>(&client, n_centres * samples);
    unsafe {
        neighbour_max_kernel::launch::<f32>(
            &client,
            tiles.cube_count(samples),
            tiles.cube_dim(),
            BufferArg::from_raw_parts(buffer::upload(&client, &a_s), a_s.len()),
            BufferArg::from_raw_parts(tiles.union_rows.clone(), tiles.blocks * tiles.u_max),
            BufferArg::from_raw_parts(tiles.union_len.clone(), tiles.blocks),
            BufferArg::from_raw_parts(tiles.local_nb.clone(), centres.ic2.len()),
            BufferArg::from_raw_parts(out.clone(), n_centres * samples),
            samples as u32,
            n_centres as u32,
            centres.n_neighbours as u32,
            nt as u32,
            tiles.tile_x as u32,
            tiles.tile_y as u32,
            tiles.u_max as u32,
        );
    }
    let got = buffer::download::<f32>(&client, out);
    for c in 0..n_centres {
        for t in 0..samples {
            let want = if t >= nt && t + nt < samples {
                (0..centres.n_neighbours)
                    .map(|j| a_s[centres.ic2[j * n_centres + c] as usize * samples + t])
                    .fold(0.0f32, f32::max)
            } else {
                0.0
            };
            assert_eq!(got[c * samples + t], want, "centre {c} t {t}");
        }
    }
}

/// Fused `neighbour_max_score_kernel` produces the bit-exact output of `neighbour_max_kernel` +
/// `local_peak_score_kernel` without the intermediate global `a_max` buffer.
#[test]
fn fused_neighbour_max_score_matches_unfused() {
    let Ok(target) = ComputeTarget::from_env() else { return };
    let client = target.client().expect("client");
    let channels = 64usize;
    let ids: Vec<usize> = (0..channels).collect();
    let positions: Vec<[f32; 2]> = (0..channels).map(|c| [(c % 2) as f32 * 32.0, (c / 2) as f32 * 20.0]).collect();
    let probe = SensorLayout::from_channel_arrays("64ch", &ids, &positions, &vec![0; channels]).expect("probe");
    let centres = TemplateCentres::new(&probe, &CentreOptions::default()).expect("centres");
    let (n_centres, samples, nt, pool) = (centres.n_centres(), 333usize, 21usize, 15usize);
    let mut state = 0x1234_5678u32;
    let a_s: Vec<f32> = (0..n_centres * samples)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) as f32 / (1u32 << 24) as f32
        })
        .collect();
    let tiles = NeighbourTiles::new(&client, &centres, samples, pool).expect("tiles");
    if !tiles.fused {
        return;
    }
    let a_s_h = buffer::upload(&client, &a_s);
    let a_max = buffer::empty::<f32>(&client, n_centres * samples);
    let ref_score = buffer::empty::<f32>(&client, n_centres * samples);
    let fused_score = buffer::empty::<f32>(&client, n_centres * samples);
    let per_centre = LaunchGeometry::channels_samples(&client, n_centres, samples);
    unsafe {
        neighbour_max_kernel::launch::<f32>(
            &client,
            tiles.cube_count(samples),
            tiles.cube_dim(),
            BufferArg::from_raw_parts(a_s_h.clone(), a_s.len()),
            BufferArg::from_raw_parts(tiles.union_rows.clone(), tiles.blocks * tiles.u_max),
            BufferArg::from_raw_parts(tiles.union_len.clone(), tiles.blocks),
            BufferArg::from_raw_parts(tiles.local_nb.clone(), centres.ic2.len()),
            BufferArg::from_raw_parts(a_max.clone(), a_s.len()),
            samples as u32,
            n_centres as u32,
            centres.n_neighbours as u32,
            nt as u32,
            tiles.tile_x as u32,
            tiles.tile_y as u32,
            tiles.u_max as u32,
        );
        local_peak_score_kernel::launch::<f32>(
            &client,
            per_centre.cube_count,
            per_centre.cube_dim,
            BufferArg::from_raw_parts(a_s_h.clone(), a_s.len()),
            BufferArg::from_raw_parts(a_max, a_s.len()),
            BufferArg::from_raw_parts(ref_score.clone(), a_s.len()),
            samples as u32,
            n_centres as u32,
            pool as u32,
        );
        neighbour_max_score_kernel::launch::<f32>(
            &client,
            tiles.cube_count(samples),
            tiles.cube_dim(),
            BufferArg::from_raw_parts(a_s_h, a_s.len()),
            BufferArg::from_raw_parts(tiles.union_rows.clone(), tiles.blocks * tiles.u_max),
            BufferArg::from_raw_parts(tiles.union_len.clone(), tiles.blocks),
            BufferArg::from_raw_parts(tiles.local_nb.clone(), centres.ic2.len()),
            BufferArg::from_raw_parts(fused_score.clone(), a_s.len()),
            samples as u32,
            n_centres as u32,
            centres.n_neighbours as u32,
            nt as u32,
            pool as u32,
            tiles.tile_x as u32,
            tiles.tile_y as u32,
            tiles.u_max as u32,
            tiles.span_x as u32,
        );
    }
    assert_eq!(buffer::download::<f32>(&client, fused_score), buffer::download::<f32>(&client, ref_score));
}

/// `detect_for_drift` omits PCA feature projection while matching `detect` bit-for-bit on every
/// spike metadata field (sample, centre, amplitude, template, size, x_um, y_um).
#[test]
fn detect_for_drift_matches_detect() {
    let Ok(target) = ComputeTarget::from_env() else { return };
    let client = target.client().expect("client");
    let (channels, samples, nt, nt0min) = (16usize, 2_000usize, 61usize, 20usize);
    let ids: Vec<usize> = (0..channels).collect();
    let positions: Vec<[f32; 2]> = (0..channels).map(|c| [(c % 2) as f32 * 32.0, (c / 2) as f32 * 20.0]).collect();
    let probe = SensorLayout::from_channel_arrays("16ch", &ids, &positions, &vec![0; channels]).expect("probe");
    let centres = TemplateCentres::new(&probe, &CentreOptions::default()).expect("centres");
    let (n_templates, n_pcs) = (3usize, 2usize);
    let mut wtemp = vec![0.0f32; n_templates * nt];
    for k in 0..n_templates {
        let width = 3.0 + k as f32 * 1.5;
        let norm =
            (0..nt).map(|j| (-(((j as f32 - nt0min as f32) / width).powi(2))).exp()).map(|v| v * v).sum::<f32>().sqrt();
        for j in 0..nt {
            wtemp[k * nt + j] = -(-(((j as f32 - nt0min as f32) / width).powi(2))).exp() / norm;
        }
    }
    let mut wpca = vec![0.0f32; n_pcs * nt];
    wpca[nt0min] = 1.0;
    wpca[nt + nt0min + 1] = 1.0;
    let templates = UniversalTemplates { nt, n_pcs, n_templates, wpca, wtemp: wtemp.clone() };
    let mut state = 0x9E37_79B9u32;
    let mut x: Vec<f32> = (0..channels * samples)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((state >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * 0.2
        })
        .collect();
    for &(trough, ch_start, amp, k) in &[(400usize, 2usize, 45.0f32, 0usize), (1_100, 8, 55.0, 2)] {
        for c in ch_start..ch_start + 4 {
            for j in 0..nt {
                x[c * samples + trough - nt0min + j] += amp * wtemp[k * nt + j];
            }
        }
    }
    let x_h = buffer::upload(&client, &x);
    let mut detector =
        UniversalDetector::new(&client, channels, samples, &centres, &templates, 9.0, nt0min).expect("detector");
    let full = detector.detect(&x_h, samples).expect("detect");
    let drift = detector.detect_for_drift(&x_h, samples).expect("detect_for_drift");
    assert!(!full.is_empty());
    assert_eq!(drift.len(), full.len());
    for (d, f) in drift.iter().zip(&full) {
        assert_eq!(d.sample, f.sample);
        assert_eq!(d.centre, f.centre);
        assert_eq!(d.amplitude.to_bits(), f.amplitude.to_bits());
        assert_eq!(d.template, f.template);
        assert_eq!(d.size, f.size);
        assert_eq!(d.x_um.to_bits(), f.x_um.to_bits());
        assert_eq!(d.y_um.to_bits(), f.y_um.to_bits());
        assert!(d.features.is_empty());
        assert_eq!(f.features.len(), centres.n_chans * n_pcs);
    }
}
