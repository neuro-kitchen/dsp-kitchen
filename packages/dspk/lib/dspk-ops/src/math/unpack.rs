//! Stored samples to scaled values on the device.
//!
//! Recordings stored as integers upload their stored values (half the bytes of f32 for int16) and
//! are scaled here with each channel's gain and offset (into the channel's unit). Values arrive as 32-bit words because
//! WGSL has no 8- or 16-bit integer types; the kernel extracts and sign-extends them.

use crate::base::compute::LaunchGeometry;
use crate::base::{DspError, SampleFormat};
use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::error::OpsResult;

use super::kernels::unpack::{FLOAT, SIGNED, UNSIGNED};
use super::kernels::{unpack_frames_kernel, unpack_stored_kernel};
use crate::core::DspFloat;

/// Bytes per upload word (WGSL has no 8- or 16-bit integers).
const WORD_BYTES: usize = size_of::<u32>();

/// Device buffer of `stored` little-endian values as 32-bit words for [`execute_unpack_stored`].
/// Uploaded as is when it fills whole words; otherwise padded through [`stored_words`]. Words are
/// read little-endian on the device, which every CubeCL target is.
pub fn upload_stored(client: &Client, stored: &[u8]) -> Handle {
    client.create(cubecl::bytes::Bytes::from_bytes_vec(stored_bytes(stored)))
}

/// Bytes needed for `stored` as whole 32-bit words.
pub fn stored_word_bytes(stored_len: usize) -> usize {
    stored_len.div_ceil(WORD_BYTES).max(1) * WORD_BYTES
}

/// Writes `stored` (as [`upload_stored`] lays it out) to the start of the existing device buffer
/// `handle` (at least [`stored_word_bytes`] bytes): no allocation, see [`crate::core::buffer::write`].
pub fn write_stored(client: &Client, handle: &Handle, stored: &[u8]) {
    crate::core::buffer::write_bytes(client, handle, cubecl::bytes::Bytes::from_bytes_vec(stored_bytes(stored)));
}

/// [`write_stored`] taking ownership of `stored` (padded in place to whole words): no copy when it
/// already fills whole words.
pub fn write_stored_owned(client: &Client, handle: &Handle, mut stored: Vec<u8>) {
    let words = stored_word_bytes(stored.len());
    stored.resize(words, 0);
    crate::core::buffer::write_bytes(client, handle, cubecl::bytes::Bytes::from_elems(stored));
}

/// `stored` padded to whole 32-bit words (copied once).
fn stored_bytes(stored: &[u8]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(stored_word_bytes(stored.len()));
    bytes.extend_from_slice(stored);
    bytes.resize(stored_word_bytes(stored.len()), 0);
    bytes
}

/// Uploads-ready words for `stored` little-endian values (padded to whole 32-bit words).
pub fn stored_words(stored: &[u8]) -> Vec<u32> {
    stored
        .chunks(WORD_BYTES)
        .map(|c| {
            let mut w = [0u8; WORD_BYTES];
            w[..c.len()].copy_from_slice(c);
            u32::from_le_bytes(w)
        })
        .collect()
}

/// Converts a device buffer of stored `format` values (`[channels, samples]`, as uploaded from
/// [`stored_words`]) into scaled `F` values in `output` using per-channel `gains` / `offsets` (device
/// buffers of `channels` values of `F`). `float64` storage is not unpacked on the device; convert
/// those on the host.
///
/// # Errors
///
/// [`DspError::UnsupportedFormat`] for `float64` storage.
#[allow(clippy::too_many_arguments)]
pub fn execute_unpack_stored<F: DspFloat>(
    client: &Client,
    words: &Handle,
    format: SampleFormat,
    gains: &Handle,
    offsets: &Handle,
    output: &Handle,
    channels: usize,
    samples: usize,
) -> OpsResult<()> {
    let (bytes, kind) = layout_of(format)?;
    let total = channels * samples;
    if total == 0 {
        return Ok(());
    }
    let geom = LaunchGeometry::elementwise(client, total);
    unsafe {
        unpack_stored_kernel::launch::<F>(
            client,
            geom.cube_count,
            geom.cube_dim,
            BufferArg::from_raw_parts(words.clone(), (total * bytes as usize).div_ceil(WORD_BYTES)),
            BufferArg::from_raw_parts(gains.clone(), channels),
            BufferArg::from_raw_parts(offsets.clone(), channels),
            BufferArg::from_raw_parts(output.clone(), total),
            samples as u32,
            total as u32,
            bytes,
            kind,
        );
    }
    Ok(())
}

/// Bytes of a stored value and how its bits are read; an error for formats scaled on the host.
fn layout_of(format: SampleFormat) -> OpsResult<(u32, u32)> {
    Ok(match format {
        SampleFormat::I8 => (1, SIGNED),
        SampleFormat::U8 => (1, UNSIGNED),
        SampleFormat::I16 => (2, SIGNED),
        SampleFormat::U16 => (2, UNSIGNED),
        SampleFormat::I24 => (3, SIGNED),
        SampleFormat::I32 => (4, SIGNED),
        SampleFormat::F32 => (4, FLOAT),
        SampleFormat::F16 => {
            return Err(DspError::UnsupportedFormat(
                "float16 samples on the device (they are scaled on the host)".into(),
            )
            .into());
        }
        SampleFormat::F64 => return Err(DspError::UnsupportedFormat("float64 samples on the device".into()).into()),
    })
}

/// [`execute_unpack_stored`] from time-major frames (a `.bin` file's bytes as they are): `words`
/// holds `samples` frames of `width` values, and output row `r` is frame value `cols[r]`. The
/// transpose happens here instead of on the host (`cols` a device buffer of `rows` `u32`).
///
/// # Errors
///
/// As [`execute_unpack_stored`].
#[allow(clippy::too_many_arguments)]
pub fn execute_unpack_frames<F: DspFloat>(
    client: &Client,
    words: &Handle,
    format: SampleFormat,
    cols: &Handle,
    gains: &Handle,
    offsets: &Handle,
    output: &Handle,
    rows: usize,
    width: usize,
    samples: usize,
) -> OpsResult<()> {
    let (bytes, kind) = layout_of(format)?;
    let total = rows * samples;
    if total == 0 {
        return Ok(());
    }
    let geom = LaunchGeometry::elementwise(client, total);
    // SAFETY: `words` holds `width · samples` values, `output` `total`, the rest `rows`
    unsafe {
        unpack_frames_kernel::launch::<F>(
            client,
            geom.cube_count,
            geom.cube_dim,
            BufferArg::from_raw_parts(words.clone(), (width * samples * bytes as usize).div_ceil(WORD_BYTES)),
            BufferArg::from_raw_parts(cols.clone(), rows),
            BufferArg::from_raw_parts(gains.clone(), rows),
            BufferArg::from_raw_parts(offsets.clone(), rows),
            BufferArg::from_raw_parts(output.clone(), total),
            samples as u32,
            width as u32,
            total as u32,
            bytes,
            kind,
        );
    }
    Ok(())
}
