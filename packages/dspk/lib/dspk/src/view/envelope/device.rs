//! Envelopes of samples already on the device (for example the output of a processing
//! pipeline): only the `[min, max]` columns are downloaded, never the samples.
//!
//! One cube per `(channel, column)` ([`LaunchGeometry::per_row`]). Each unit folds a strided share
//! of the column (neighbouring units read neighbouring samples), then the cube merges the partial
//! results pairwise in shared memory. Column edges come from the host as sample offsets, so any
//! [`Columns`] (even pixel columns or pyramid buckets) runs the same kernel, with 32-bit indices
//! only (WebGPU has no 64-bit integers). NaN samples are skipped, as on the host.

use cubecl::prelude::*;
use cubecl::server::Handle;
use dspk_ops::base::compute::LaunchGeometry;
use dspk_ops::base::{DspError, DspResult};

use super::fold::{Columns, finish};
use super::kernels::{PAIR, envelope_kernel};

/// `[min, max]` per column of every channel of a `[channels, samples]` buffer on the device
/// (channel-major; it holds recording samples `first..first + samples`), as
/// `out[channel · columns.count() + x]`. Columns are clipped to the buffer; columns with no
/// sample (or only NaN) are NaN, as on the host.
pub fn envelope_on_device<F: Float + CubeElement>(
    client: &Client,
    input: &Handle,
    channels: usize,
    samples: usize,
    first: u64,
    columns: Columns,
) -> DspResult<Vec<[f32; 2]>> {
    let last = first + samples as u64;
    let Some(out) = envelope_launch::<F>(client, input, channels, samples, first, first..last, columns)? else {
        return Ok(Vec::new());
    };
    let mut env = envelope_pairs::<F>(&client.read_one_unchecked(out));
    finish(&mut env);
    Ok(env)
}

/// Launches [`envelope_on_device`]'s reduction without reading it back (a browser reads back
/// only asynchronously), counting only the buffer's samples inside `valid` (recording samples:
/// a processed block's settling halo stays out). Returns the device buffer of
/// `channels × columns.count()` `[min, max]` pairs of `F`, `[+∞, −∞]` where no sample fell
/// ([`envelope_pairs`] reads them; [`finish`] turns those into NaN once every part is merged),
/// or `None` when there is nothing to reduce.
pub fn envelope_launch<F: Float + CubeElement>(
    client: &Client,
    input: &Handle,
    channels: usize,
    samples: usize,
    first: u64,
    valid: std::ops::Range<u64>,
    columns: Columns,
) -> DspResult<Option<Handle>> {
    envelope_launch_mapped::<F>(client, input, channels, samples, first, valid, columns, None)
}

/// A run of pointwise ops on the device, as `dspk-ops`' `PointwiseRun` holds it: `count` codes
/// (`u32`) and `2 · count` parameters of the element type (`dspk_ops::base::compute::POINTWISE_*`).
pub struct PointwiseMap<'a> {
    pub codes: &'a Handle,
    pub params: &'a Handle,
    pub count: usize,
}

/// [`envelope_launch`] with every sample first mapped through `map` (a chain's last pointwise
/// ops, folded into the reduction so their output is never written); `None`: as it is.
#[allow(clippy::too_many_arguments)]
pub fn envelope_launch_mapped<F: Float + CubeElement>(
    client: &Client,
    input: &Handle,
    channels: usize,
    samples: usize,
    first: u64,
    valid: std::ops::Range<u64>,
    columns: Columns,
    map: Option<PointwiseMap<'_>>,
) -> DspResult<Option<Handle>> {
    let count = columns.count();
    if channels == 0 || count == 0 {
        return Ok(None);
    }
    let values = channels.checked_mul(samples).filter(|&v| u32::try_from(v).is_ok());
    let rows = channels.checked_mul(count).filter(|&r| u32::try_from(r * PAIR as usize).is_ok());
    let (Some(values), Some(rows)) = (values, rows) else {
        return Err(DspError::InvalidConfig(format!(
            "{channels} channels × {samples} samples / {count} columns exceed 32-bit device indexing"
        )));
    };

    // Column edges as offsets into the buffer, clipped to it and to `valid`
    let (lo, hi) = (valid.start.max(first), valid.end.min(first + samples as u64).max(valid.start.max(first)));
    let offset = |s: u64| (s.clamp(lo, hi) - first) as u32;
    let edges: Vec<u32> = (0..count).map(|x| offset(columns.start(x))).chain([offset(columns.end())]).collect();
    let longest = edges.windows(2).map(|w| w[1].saturating_sub(w[0])).max().unwrap_or(0) as usize;

    let edges_handle = client.create_from_slice(u32::as_bytes(&edges));
    // No map: one identity op bound but not applied (a binding may not be empty)
    let (map_codes, map_params, map_count) = match &map {
        Some(m) if m.count > 0 => (m.codes.clone(), m.params.clone(), m.count),
        _ => (
            client.create_from_slice(u32::as_bytes(&[0u32])),
            client.create_from_slice(&vec![0u8; 2 * size_of::<F>()]),
            0,
        ),
    };
    let out = client.empty(rows * PAIR as usize * std::mem::size_of::<F>());
    let geom = LaunchGeometry::per_row(client, rows, longest);
    unsafe {
        envelope_kernel::launch::<F>(
            client,
            geom.cube_count,
            geom.cube_dim,
            BufferArg::from_raw_parts(input.clone(), values),
            BufferArg::from_raw_parts(edges_handle, edges.len()),
            BufferArg::from_raw_parts(out.clone(), rows * PAIR as usize),
            BufferArg::from_raw_parts(map_codes, map_count.max(1)),
            BufferArg::from_raw_parts(map_params, 2 * map_count.max(1)),
            map_count as u32,
            count as u32,
            rows as u32,
            samples as u32,
            geom.cube_dim.x,
        );
    }
    Ok(Some(out))
}

/// The `[min, max]` pairs of an [`envelope_launch`] output read back as bytes (before
/// [`finish`]: columns no sample reached are still `[+∞, −∞]`, so parts merge).
pub fn envelope_pairs<F: Float + CubeElement>(bytes: &[u8]) -> Vec<[f32; 2]> {
    F::from_bytes(bytes)
        .as_chunks::<{ PAIR as usize }>()
        .0
        .iter()
        .map(|p| [p[0].to_f32().unwrap_or(f32::NAN), p[1].to_f32().unwrap_or(f32::NAN)])
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::view::envelope::fold::{EMPTY, fold_row};
    use dspk_ops::base::compute::{ComputeTarget, ComputeTask};

    fn host(row: &[f32], columns: Columns) -> Vec<[f32; 2]> {
        let mut acc = vec![EMPTY; columns.count()];
        fold_row(row, columns.start(0), columns, &mut acc);
        finish(&mut acc);
        acc
    }

    struct Matches;

    impl ComputeTask for Matches {
        type Output = ();
        fn run(self, client: Client) {
            let (channels, samples, first) = (3usize, 70_001usize, 1_000u64);
            let mut data: Vec<f32> = (0..channels * samples).map(|i| ((i * 7919) % 1013) as f32 - 500.0).collect();
            data[samples + 12_345] = f32::NAN;
            data[2 * samples..2 * samples + 40].fill(f32::NAN);
            let input = client.create_from_slice(f32::as_bytes(&data));
            for columns in [
                Columns::Even { start: first, len: samples as u64, width: 97 },
                Columns::Even { start: first + 5, len: 20, width: 64 },
                Columns::Buckets { origin: first, size: 40, count: 1_751 },
                Columns::Even { start: first, len: samples as u64, width: 1 },
            ] {
                let env = envelope_on_device::<f32>(&client, &input, channels, samples, first, columns).unwrap();
                for c in 0..channels {
                    let row = &data[c * samples..(c + 1) * samples];
                    let (from, to) = (columns.start(0) - first, columns.end().min(first + samples as u64) - first);
                    let expected = host(&row[from as usize..to as usize], columns);
                    let got = &env[c * columns.count()..(c + 1) * columns.count()];
                    for (x, (g, e)) in got.iter().zip(&expected).enumerate() {
                        let same = |a: f32, b: f32| a == b || (a.is_nan() && b.is_nan());
                        assert!(
                            same(g[0], e[0]) && same(g[1], e[1]),
                            "{} channel {c} column {x}: {g:?} vs {e:?} ({columns:?})",
                            client.name()
                        );
                    }
                }
            }
        }
    }

    /// Samples outside `valid` (a processed block's halo) never reach a column.
    struct Valid;

    impl ComputeTask for Valid {
        type Output = ();
        fn run(self, client: Client) {
            let (samples, first) = (1_000usize, 500u64);
            // Halo values far outside the interior's range
            let data: Vec<f32> =
                (0..samples).map(|i| if !(100..900).contains(&i) { 1e6 } else { (i % 17) as f32 }).collect();
            let input = client.create_from_slice(f32::as_bytes(&data));
            let columns = Columns::Even { start: first, len: samples as u64, width: 10 };
            let out = envelope_launch::<f32>(&client, &input, 1, samples, first, first + 100..first + 900, columns)
                .unwrap()
                .unwrap();
            let mut env = envelope_pairs::<f32>(&client.read_one_unchecked(out));
            finish(&mut env);
            assert!(env[0][0].is_nan() && env[9][0].is_nan(), "columns wholly in the halo are empty: {env:?}");
            for x in 1..9 {
                assert!(env[x][1] <= 16.0, "{} column {x}: {:?}", client.name(), env[x]);
            }
        }
    }

    #[test]
    fn device_envelope_leaves_out_samples_outside_valid() {
        for target in ComputeTarget::for_tests() {
            target.run(Valid).expect("compiled-in runtime");
        }
    }

    #[test]
    fn device_envelope_matches_host_fold() {
        let targets = ComputeTarget::for_tests();
        assert!(!targets.is_empty(), "no CubeCL runtime compiled in");
        for target in targets {
            target.run(Matches).expect("compiled-in runtime");
        }
    }
}
