//! Post-session finalization: streams a completed `raw.bin` into a compressed lossless `raw.zarr`
//! store in bounded constant memory, verifies sample count integrity, and removes `raw.bin` (and
//! its sidecars) so device storage never bloats.

use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

use dspk_ops::base::{DspError, DspResult};
use serde::{Deserialize, Serialize};

use super::bin_writer::{RawBinWriter, bin_blocks_path, bin_meta_path};
use super::{LiveBlock, LiveLayout, LiveZarrWriter, sample_time_ns};
use crate::io::ZarrOptions;

/// Result of converting a completed `raw.bin` into a compressed `raw.zarr` store.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FinalizedReport {
    pub zarr_path: PathBuf,
    pub samples: u64,
    pub raw_bin_bytes: u64,
    pub zarr_bytes: u64,
    pub compression_ratio: f64,
    pub bin_deleted: bool,
}

/// Converts `bin_path` (sample-major `[samples, channels]`) into a compressed Zarr store at
/// `zarr_path` in bounded chunk-sized memory, verifies exact sample count, and optionally deletes
/// `bin_path` and its sidecars (`raw.bin.json`, `raw.bin.blocks.jsonl`).
pub fn finalize_bin_to_zarr(
    bin_path: &Path,
    zarr_path: &Path,
    layout: &LiveLayout,
    options: &ZarrOptions,
    delete_bin: bool,
    overwrite_zarr: bool,
) -> DspResult<FinalizedReport> {
    if overwrite_zarr && zarr_path.exists() {
        std::fs::remove_dir_all(zarr_path)
            .map_err(|e| DspError::Io(format!("{}: cannot overwrite existing zarr: {e}", zarr_path.display())))?;
    }

    let raw_bin_bytes = std::fs::metadata(bin_path)
        .map_err(|e| DspError::Io(format!("{}: {e}", bin_path.display())))?
        .len();
    let total_samples = RawBinWriter::samples_on_disk(bin_path, layout)?;
    let frame_bytes = layout.frame_bytes();
    let channels = layout.channel_count();
    let bps = layout.format.bytes();

    let mut writer = LiveZarrWriter::create(zarr_path, layout, options)?;
    let chunk_samples = options.chunk_samples.max(1);
    let mut reader = File::open(bin_path).map_err(|e| DspError::Io(format!("{}: {e}", bin_path.display())))?;

    // Stream chunk by chunk in bounded memory: sample-major -> channel-major -> LiveZarrWriter
    let mut sample_major = vec![0u8; chunk_samples * frame_bytes];
    let mut channel_major = vec![0u8; chunk_samples * frame_bytes];
    let mut first_sample = 0u64;

    while first_sample < total_samples {
        let take = ((total_samples - first_sample) as usize).min(chunk_samples);
        let bytes_needed = take * frame_bytes;
        reader
            .read_exact(&mut sample_major[..bytes_needed])
            .map_err(|e| DspError::Io(format!("{}: read at sample {first_sample}: {e}", bin_path.display())))?;

        let ch_stride = take * bps;
        for s in 0..take {
            let frame_off = s * frame_bytes;
            for c in 0..channels {
                let src_off = frame_off + c * bps;
                let dst_off = c * ch_stride + s * bps;
                channel_major[dst_off..dst_off + bps].copy_from_slice(&sample_major[src_off..src_off + bps]);
            }
        }

        let block = LiveBlock {
            first_sample,
            samples: take,
            source_time_ns: sample_time_ns(first_sample, layout.sample_rate),
            received_unix_ns: 0,
            lost_before: 0,
            data: channel_major[..bytes_needed].to_vec(),
        };
        writer.push(&block)?;
        first_sample += take as u64;
    }

    let zarr_samples = writer.finish()?;
    if zarr_samples != total_samples {
        return Err(DspError::Io(format!(
            "{}: finalized sample count mismatch (zarr={zarr_samples}, bin={total_samples}); keeping raw.bin",
            zarr_path.display()
        )));
    }

    let zarr_bytes = dir_size_bytes(zarr_path);
    let compression_ratio = if zarr_bytes > 0 { raw_bin_bytes as f64 / zarr_bytes as f64 } else { 1.0 };

    let mut bin_deleted = false;
    if delete_bin {
        std::fs::remove_file(bin_path)
            .map_err(|e| DspError::Io(format!("{}: cannot remove after finalization: {e}", bin_path.display())))?;
        let _ = std::fs::remove_file(bin_meta_path(bin_path));
        let _ = std::fs::remove_file(bin_blocks_path(bin_path));
        bin_deleted = true;
    }

    Ok(FinalizedReport {
        zarr_path: zarr_path.to_path_buf(),
        samples: zarr_samples,
        raw_bin_bytes,
        zarr_bytes,
        compression_ratio,
        bin_deleted,
    })
}

/// Recursively computes the total on-disk byte size of a file or directory (used for Zarr reports).
pub fn dir_size_bytes(path: &Path) -> u64 {
    let Ok(meta) = std::fs::metadata(path) else {
        return 0;
    };
    if meta.is_file() {
        return meta.len();
    }
    let Ok(entries) = std::fs::read_dir(path) else {
        return 0;
    };
    entries.flatten().map(|e| dir_size_bytes(&e.path())).sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::ZarrRecording;
    use crate::io::live::{Generator, GeneratorParams, LiveSource, RAW_BIN, RAW_ZARR};
    use dspk_ops::base::{RecordingSource, SampleFormat};

    #[test]
    fn converts_raw_bin_to_compressed_zarr_losslessly_and_deletes_bin() {
        let dir = std::env::temp_dir().join(format!("dspk_finalize_bin_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let params = GeneratorParams {
            channels: 4,
            sample_rate_hz: 1000.0,
            format: SampleFormat::I16,
            ..Default::default()
        };
        let generator = Generator::new("gen", &params).unwrap();
        let layout = generator.layout().clone();
        let bin_path = dir.join(RAW_BIN);
        let zarr_path = dir.join(RAW_ZARR);

        let mut writer = RawBinWriter::create(&bin_path, &layout, true).unwrap();
        let mut expected = Vec::new();
        for start in (0u64..200).step_by(25) {
            let block = generator.block_at(start, 25).unwrap();
            writer.push(&block).unwrap();
            expected.push(block);
        }
        assert_eq!(writer.finish().unwrap(), 200);

        let opts = ZarrOptions { chunk_samples: 64, ..Default::default() };
        let report = finalize_bin_to_zarr(&bin_path, &zarr_path, &layout, &opts, true, true).unwrap();
        assert_eq!(report.samples, 200);
        assert!(report.bin_deleted);
        assert!(!bin_path.exists(), "raw.bin must be deleted after verified conversion");
        assert!(zarr_path.exists());

        let rec = ZarrRecording::open(&zarr_path).unwrap();
        assert_eq!(rec.info().samples, 200);
        let mut out = vec![0.0f32; 4 * 200];
        rec.read(&[0, 1, 2, 3], 0..200, &mut out).unwrap();
        for b in &expected {
            let vals = b.to_f32(&layout);
            for c in 0..4 {
                for s in 0..25 {
                    assert_eq!(out[c * 200 + b.first_sample as usize + s], vals[c * 25 + s]);
                }
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
