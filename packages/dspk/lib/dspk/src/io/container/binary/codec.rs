//! Little-endian sample decoding / encoding shared by the binary formats.

use dspk_ops::base::{RecordingInfo, SampleFormat};

/// Calls `$f::<B, T>(… , value)` for the stored type of `$format` (`B` bytes, little-endian).
macro_rules! with_format {
    ($format:expr, $f:ident($($arg:expr),*)) => {
        match $format {
            SampleFormat::I8 => $f::<1>($($arg,)* |b| i8::from_le_bytes(b) as f32),
            SampleFormat::U8 => $f::<1>($($arg,)* |b: [u8; 1]| b[0] as f32),
            SampleFormat::I16 => $f::<2>($($arg,)* |b| i16::from_le_bytes(b) as f32),
            SampleFormat::U16 => $f::<2>($($arg,)* |b| u16::from_le_bytes(b) as f32),
            SampleFormat::I24 => $f::<3>($($arg,)* |b: [u8; 3]| (i32::from_le_bytes([0, b[0], b[1], b[2]]) >> 8) as f32),
            SampleFormat::I32 => $f::<4>($($arg,)* |b| i32::from_le_bytes(b) as f32),
            SampleFormat::F16 => $f::<2>($($arg,)* |b| dspk_ops::base::recording::f16_to_f32(u16::from_le_bytes(b))),
            SampleFormat::F32 => $f::<4>($($arg,)* f32::from_le_bytes),
            SampleFormat::F64 => $f::<8>($($arg,)* |b| f64::from_le_bytes(b) as f32),
        }
    };
}

/// Channels a time-major decoder writes together: each frame gives one short read for the
/// group, written to `GROUP` sequential row streams (measured fastest of 8, 16, 32 and of
/// square tiles: 385 int16 channels × 30 000 frames, 25 ms against 78 ms frame by frame).
const GROUP: usize = 16;

/// Frames per block of the time-major decoders: about 256 KiB, so a block stays in L2 while each
/// channel group reads it (at least 16 frames).
fn block_frames(frame_bytes: usize) -> usize {
    ((256 << 10) / frame_bytes.max(1)).max(16)
}

/// Transposes `n` interleaved frames of `frame_bytes` into channel-major rows of `out`
/// (`out[i · n + s]`, `cols.len()` rows): `put(dst, frame, c)` writes column `c` of `frame` to
/// `dst`. Large reads are split by time across rayon's threads (each thread reads its own frames
/// and writes its own piece of every row), where there are threads: not in a browser, whose
/// rayon has none.
#[inline(always)]
fn transpose<T: Send, C: Copy + Sync>(
    frames: &[u8],
    frame_bytes: usize,
    cols: &[C],
    n: usize,
    out: &mut [T],
    put: impl Fn(&mut T, &[u8], C) + Sync,
) {
    if n == 0 || cols.is_empty() {
        return;
    }
    let mut rows: Vec<&mut [T]> = out.chunks_mut(n).take(cols.len()).collect();
    #[cfg(all(any(feature = "view", feature = "zarr"), not(target_family = "wasm")))]
    {
        use rayon::prelude::*;
        // Below about a million samples a split costs more than it saves
        let parts = if n * cols.len() < 1 << 20 { 1 } else { rayon::current_num_threads().min(n / 1024).max(1) };
        if parts > 1 {
            let step = n.div_ceil(parts);
            let mut pieces: Vec<Vec<&mut [T]>> =
                (0..n.div_ceil(step)).map(|_| Vec::with_capacity(cols.len())).collect();
            for row in rows {
                for (k, piece) in row.chunks_mut(step).enumerate() {
                    pieces[k].push(piece);
                }
            }
            pieces.into_par_iter().enumerate().for_each(|(k, mut rows)| {
                let t0 = k * step;
                let t1 = (t0 + step).min(n);
                transpose_rows(&frames[t0 * frame_bytes..t1 * frame_bytes], frame_bytes, cols, &mut rows, &put);
            });
            return;
        }
    }
    transpose_rows(&frames[..n * frame_bytes], frame_bytes, cols, &mut rows, &put);
}

/// [`transpose`] on one thread: every frame of `frames` into `rows` (one per column, each as
/// long as there are frames). Block by block (L2), [`GROUP`] channels at a time.
#[inline(always)]
fn transpose_rows<T, C: Copy>(
    frames: &[u8],
    frame_bytes: usize,
    cols: &[C],
    rows: &mut [&mut [T]],
    put: &impl Fn(&mut T, &[u8], C),
) {
    let mut t0 = 0;
    for block in frames.chunks(block_frames(frame_bytes) * frame_bytes) {
        let m = block.len() / frame_bytes;
        for (group, rows) in cols.chunks(GROUP).zip(rows.chunks_mut(GROUP)) {
            if let Ok(group) = <&[C; GROUP]>::try_from(group) {
                let mut each = rows.iter_mut();
                let dst: [&mut [T]; GROUP] = std::array::from_fn(|_| {
                    let row = each.next().expect("a row per column");
                    &mut row[t0..t0 + m]
                });
                for (s, frame) in block.chunks_exact(frame_bytes).enumerate() {
                    for j in 0..GROUP {
                        put(&mut dst[j][s], frame, group[j]);
                    }
                }
            } else {
                for (&c, row) in group.iter().zip(rows.iter_mut()) {
                    for (d, frame) in row[t0..t0 + m].iter_mut().zip(block.chunks_exact(frame_bytes)) {
                        put(d, frame, c);
                    }
                }
            }
        }
        t0 += m;
    }
}

/// Applies each channel's gain and offset to time-major stored values (`out[t · channels + c]`)
/// of `info`'s channels, giving µV.
pub fn scale_frames(info: &RecordingInfo, out: &mut [f32]) {
    let ch = &info.channels;
    if ch.is_empty() {
        return;
    }
    let (g, o) = (ch[0].gain, ch[0].offset);
    if ch.iter().all(|c| c.gain == g && c.offset == o) {
        if (g, o) != (1.0, 0.0) {
            out.iter_mut().for_each(|v| *v = *v * g + o);
        }
        return;
    }
    let (gains, offsets): (Vec<f32>, Vec<f32>) = ch.iter().map(|c| (c.gain, c.offset)).unzip();
    for frame in out.chunks_exact_mut(ch.len()) {
        for ((v, g), o) in frame.iter_mut().zip(&gains).zip(&offsets) {
            *v = *v * g + o;
        }
    }
}

/// Decodes `channels` (`(stored channel, gain, offset)`) of `n` interleaved frames of `frame_bytes`
/// each into channel-major µV rows of `out` (`out[i · n + s]`) ([`transpose`]).
pub fn decode_frames(
    format: SampleFormat,
    frames: &[u8],
    frame_bytes: usize,
    channels: &[(usize, f32, f32)],
    n: usize,
    out: &mut [f32],
) {
    fn run<const B: usize>(
        frames: &[u8],
        frame_bytes: usize,
        channels: &[(usize, f32, f32)],
        n: usize,
        out: &mut [f32],
        value: impl Fn([u8; B]) -> f32 + Sync,
    ) {
        transpose(frames, frame_bytes, channels, n, out, |d, frame, (ch, gain, offset)| {
            let b: [u8; B] = frame[ch * B..ch * B + B].try_into().expect("sample inside frame");
            *d = value(b) * gain + offset;
        });
    }
    with_format!(format, run(frames, frame_bytes, channels, n, out))
}

/// Copies the stored values of block columns `cols` into channel-major `out` (`bytes` per value).
/// The block is `[n][width]` values when `time_major`, else `[width][n]`.
pub fn select_stored(
    block: &[u8],
    time_major: bool,
    width: usize,
    n: usize,
    cols: &[usize],
    bytes: usize,
    out: &mut [u8],
) {
    fn frames<const B: usize>(block: &[u8], width: usize, n: usize, cols: &[usize], out: &mut [u8]) {
        let (out, _) = out.as_chunks_mut::<B>();
        transpose(block, width * B, cols, n, out, |d, frame, c| {
            *d = frame[c * B..c * B + B].try_into().expect("sample inside frame");
        });
    }
    if time_major {
        match bytes {
            1 => frames::<1>(block, width, n, cols, out),
            2 => frames::<2>(block, width, n, cols, out),
            3 => frames::<3>(block, width, n, cols, out),
            4 => frames::<4>(block, width, n, cols, out),
            8 => frames::<8>(block, width, n, cols, out),
            other => unreachable!("{other}-byte samples"),
        }
    } else {
        for (i, &c) in cols.iter().enumerate() {
            out[i * n * bytes..(i + 1) * n * bytes].copy_from_slice(&block[c * n * bytes..(c + 1) * n * bytes]);
        }
    }
}

/// Decoded values in memory order to little-endian (a no-op on little-endian hosts).
pub fn native_to_le(values: &mut [u8], bytes: usize) {
    if cfg!(target_endian = "big") {
        for v in values.chunks_exact_mut(bytes) {
            v.reverse();
        }
    }
}

/// Appends `value_uv` to `dst` as a stored sample (integers are rounded and saturated).
#[inline(always)]
pub fn encode(format: SampleFormat, value_uv: f32, gain: f32, offset: f32, dst: &mut Vec<u8>) {
    let stored = (value_uv - offset) / gain;
    match format {
        SampleFormat::I8 => dst.extend_from_slice(&(stored.round() as i8).to_le_bytes()),
        SampleFormat::U8 => dst.push(stored.round() as u8),
        SampleFormat::I16 => dst.extend_from_slice(&(stored.round() as i16).to_le_bytes()),
        SampleFormat::U16 => dst.extend_from_slice(&(stored.round() as u16).to_le_bytes()),
        SampleFormat::I24 => {
            dst.extend_from_slice(&(stored.round() as i32).clamp(-(1 << 23), (1 << 23) - 1).to_le_bytes()[..3])
        }
        SampleFormat::I32 => dst.extend_from_slice(&(stored.round() as i32).to_le_bytes()),
        SampleFormat::F16 => dst.extend_from_slice(&dspk_ops::base::recording::f32_to_f16(stored).to_le_bytes()),
        SampleFormat::F32 => dst.extend_from_slice(&stored.to_le_bytes()),
        SampleFormat::F64 => dst.extend_from_slice(&(stored as f64).to_le_bytes()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The grouped decoders give, for every format, exactly the per-sample result (sizes not a
    /// multiple of the group or block, channels out of order and repeated, serial and threaded).
    #[test]
    fn grouped_decoders_match_sample_by_sample() {
        let formats = [
            SampleFormat::I8,
            SampleFormat::U8,
            SampleFormat::I16,
            SampleFormat::U16,
            SampleFormat::I24,
            SampleFormat::I32,
            SampleFormat::F16,
            SampleFormat::F32,
            SampleFormat::F64,
        ];
        let width = 70usize;
        let cols: Vec<usize> = (0..width).rev().chain([3, 3, 69]).collect();
        let picked: Vec<(usize, f32, f32)> = cols.iter().map(|&c| (c, 0.5 + c as f32 * 0.01, c as f32 - 7.0)).collect();
        // Serial, then split across threads (≥ 2²⁰ samples)
        for (format, n) in formats.into_iter().flat_map(|f| [(f, 1_500usize), (f, 16_000)]) {
            let b = format.bytes();
            let bytes: Vec<u8> = (0..n * width * b).map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u8).collect();
            let mut want = vec![0.0f32; cols.len() * n];
            let mut one = [0.0f32; 1];
            for (i, &(c, g, o)) in picked.iter().enumerate() {
                for s in 0..n {
                    let at = (s * width + c) * b;
                    format.decode(&bytes[at..at + b], &mut one, g, o);
                    want[i * n + s] = one[0];
                }
            }
            let mut got = vec![0.0f32; cols.len() * n];
            decode_frames(format, &bytes, width * b, &picked, n, &mut got);
            for (k, (g, w)) in got.iter().zip(&want).enumerate() {
                assert!(g.to_bits() == w.to_bits() || (g.is_nan() && w.is_nan()), "{format:?} value {k}: {g} != {w}");
            }
            let mut stored = vec![0u8; cols.len() * n * b];
            select_stored(&bytes, true, width, n, &cols, b, &mut stored);
            for (i, &c) in cols.iter().enumerate() {
                for s in 0..n {
                    let at = (s * width + c) * b;
                    assert_eq!(stored[(i * n + s) * b..(i * n + s + 1) * b], bytes[at..at + b], "{format:?} stored");
                }
            }
        }
    }

    #[test]
    fn test_roundtrip_and_saturation() {
        let mut bytes = Vec::new();
        for v in [-5.0f32, 0.0, 7.4, 1e9] {
            encode(SampleFormat::I16, v, 0.5, 0.0, &mut bytes);
        }
        let mut out = [0.0f32; 4];
        SampleFormat::I16.decode(&bytes, &mut out, 0.5, 0.0);
        assert_eq!(out, [-5.0, 0.0, 7.5, i16::MAX as f32 * 0.5]);

        // Two interleaved frames of three channels; channels 2 and 0 requested.
        let mut frames = Vec::new();
        for v in [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0] {
            encode(SampleFormat::I16, v, 1.0, 0.0, &mut frames);
        }
        let mut rows = [0.0f32; 4];
        decode_frames(SampleFormat::I16, &frames, 6, &[(2, 2.0, 1.0), (0, 1.0, 0.0)], 2, &mut rows);
        assert_eq!(rows, [7.0, 13.0, 1.0, 4.0]);

        // Every format round-trips through encode / decode
        for format in SampleFormat::ALL {
            let mut b = Vec::new();
            // Values every format holds (uint16 has no negatives, int8 stops at 127)
            for v in [0.0f32, 42.0, 100.0] {
                encode(format, v, 1.0, 0.0, &mut b);
            }
            let mut back = [0.0f32; 3];
            format.decode(&b, &mut back, 1.0, 0.0);
            assert_eq!(back, [0.0, 42.0, 100.0], "{format:?}");
        }

        let mut f = Vec::new();
        encode(SampleFormat::F32, 3.25, 1.0, 0.0, &mut f);
        let mut v = [0.0f32];
        SampleFormat::F32.decode(&f, &mut v, 1.0, 0.0);
        assert_eq!(v, [3.25]);
    }
}
