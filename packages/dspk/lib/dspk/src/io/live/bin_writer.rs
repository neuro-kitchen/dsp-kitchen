//! Sequential raw binary writer for live recording: zero compression/chunking overhead on the
//! real-time hot path, with lock-free concurrent `pread` read-back for mid-run history queries.
//!
//! Layout on disk (sample-major, interleaved frames `[samples, channels]`, little-endian):
//! - `raw.bin` (or `raw-<source>.bin`): `sample_index * channels * format.bytes()` gives the exact
//!   byte offset of any sample in O(1), so appending never rewrites earlier channels and readers
//!   can issue positional `pread` calls concurrently without locking the writer.
//! - `raw.bin.json` (sidecar): [`RawBinMeta`] (source name, channels, sample rate, format, stored
//!   sample count, `live` flag) used by mid-run readers, post-session `.bin → .zarr` finalization,
//!   and crash recovery.
//! - `raw.blocks.jsonl` (sidecar): one `[first_sample, source_time_ns, received_unix_ns, lost_before]`
//!   JSON array per block so block-level clock metadata survives into the finalized Zarr store.

use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Write};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use dspk_ops::base::{ChannelInfo, DspError, DspResult, SampleFormat, SampleRate};
use serde::{Deserialize, Serialize};

use super::{LiveBlock, LiveLayout};

/// Default raw binary file name in a single-source recording folder.
pub const RAW_BIN: &str = "raw.bin";

/// Maximum interval between writer flushes so concurrent readers and crash recovery see fresh data.
const FLUSH_INTERVAL: Duration = Duration::from_secs(1);

/// Sidecar metadata path for a `raw.bin` file (`raw.bin` → `raw.bin.json`).
pub fn bin_meta_path(bin_path: &Path) -> PathBuf {
    let mut os = bin_path.as_os_str().to_os_string();
    os.push(".json");
    PathBuf::from(os)
}

/// Sidecar block-timing log path for a `raw.bin` file (`raw.bin` → `raw.bin.blocks.jsonl`).
pub fn bin_blocks_path(bin_path: &Path) -> PathBuf {
    let mut os = bin_path.as_os_str().to_os_string();
    os.push(".blocks.jsonl");
    PathBuf::from(os)
}

/// Persistent metadata describing a `raw.bin` file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RawBinMeta {
    pub source: String,
    pub sample_rate_hz: f64,
    pub channels: Vec<ChannelInfo>,
    pub format: SampleFormat,
    /// Samples written so far (updated on flush and finish; on crash, `file_len / frame_bytes`
    /// gives the exact count of complete frames on disk).
    pub samples: u64,
    pub live: bool,
}

impl RawBinMeta {
    pub fn to_layout(&self) -> DspResult<LiveLayout> {
        Ok(LiveLayout {
            name: self.source.clone(),
            channels: self.channels.clone(),
            sample_rate: SampleRate::new(self.sample_rate_hz)?,
            format: self.format,
        })
    }

    pub fn read(bin_path: &Path) -> DspResult<Self> {
        let meta_path = bin_meta_path(bin_path);
        let text = std::fs::read_to_string(&meta_path)
            .map_err(|e| DspError::Io(format!("{}: {e}", meta_path.display())))?;
        serde_json::from_str(&text)
            .map_err(|e| DspError::Io(format!("{}: invalid raw bin meta: {e}", meta_path.display())))
    }

    pub fn write(&self, bin_path: &Path) -> DspResult<()> {
        let meta_path = bin_meta_path(bin_path);
        let tmp = meta_path.with_extension("json.tmp");
        let bytes = serde_json::to_vec_pretty(self)
            .map_err(|e| DspError::Io(format!("{}: {e}", meta_path.display())))?;
        std::fs::write(&tmp, bytes).map_err(|e| DspError::Io(format!("{}: {e}", tmp.display())))?;
        std::fs::rename(&tmp, &meta_path).map_err(|e| DspError::Io(format!("{}: {e}", meta_path.display())))?;
        Ok(())
    }
}

/// Sequential, sample-major raw binary recorder for live acquisition.
pub struct RawBinWriter {
    path: PathBuf,
    layout: LiveLayout,
    file: BufWriter<File>,
    blocks_file: BufWriter<File>,
    /// Reusable frame-interleaving scratch buffer (avoids per-block heap allocation).
    scratch: Vec<u8>,
    samples: u64,
    last_flush: Instant,
}

impl RawBinWriter {
    /// Creates `path` for `layout`'s raw data. Fails if `path` exists unless `overwrite` is true.
    pub fn create(path: &Path, layout: &LiveLayout, overwrite: bool) -> DspResult<Self> {
        if !matches!(
            layout.format,
            SampleFormat::I16 | SampleFormat::I32 | SampleFormat::F16 | SampleFormat::F32 | SampleFormat::F64
        ) {
            return Err(DspError::UnsupportedFormat(format!(
                "live raw.bin stores int16, int32, float16, float32 or float64, not {}",
                layout.format.name()
            )));
        }
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        if path.exists() && !overwrite {
            return Err(DspError::Io(format!("{} exists already: a recording is never overwritten", path.display())));
        }
        let mut opts = OpenOptions::new();
        opts.write(true);
        if overwrite {
            opts.create(true).truncate(true);
        } else {
            opts.create_new(true);
        }
        let file = opts.open(path).map_err(|e| DspError::Io(format!("{}: {e}", path.display())))?;

        let blocks_path = bin_blocks_path(path);
        let mut bopts = OpenOptions::new();
        bopts.write(true);
        if overwrite {
            bopts.create(true).truncate(true);
        } else {
            bopts.create_new(true);
        }
        let blocks_file =
            bopts.open(&blocks_path).map_err(|e| DspError::Io(format!("{}: {e}", blocks_path.display())))?;

        let meta = RawBinMeta {
            source: layout.name.clone(),
            sample_rate_hz: layout.sample_rate.rate_hz(),
            channels: layout.channels.clone(),
            format: layout.format,
            samples: 0,
            live: true,
        };
        meta.write(path)?;

        Ok(Self {
            path: path.to_path_buf(),
            layout: layout.clone(),
            file: BufWriter::with_capacity(256 << 10, file),
            blocks_file: BufWriter::with_capacity(32 << 10, blocks_file),
            scratch: Vec::new(),
            samples: 0,
            last_flush: Instant::now(),
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn layout(&self) -> &LiveLayout {
        &self.layout
    }

    /// Samples appended so far.
    pub fn stored_samples(&self) -> u64 {
        self.samples
    }

    /// Total raw bytes written so far (`samples * frame_bytes`).
    pub fn bytes_written(&self) -> u64 {
        self.samples * self.layout.frame_bytes() as u64
    }

    /// Appends a channel-major [`LiveBlock`] as sample-major frames (`[samples, channels]`).
    /// Any sample gap before `block.first_sample` is zero-filled so sample indices stay exact.
    pub fn push(&mut self, block: &LiveBlock) -> DspResult<()> {
        block.check(&self.layout)?;
        if block.first_sample < self.samples {
            return Err(DspError::InvalidConfig(format!(
                "block at sample {} after sample {}: blocks arrive in order",
                block.first_sample, self.samples
            )));
        }
        let gap = block.first_sample - self.samples;
        let frame_bytes = self.layout.frame_bytes();
        if gap > 0 {
            let zero_bytes = gap as usize * frame_bytes;
            if self.scratch.len() < zero_bytes {
                self.scratch.resize(zero_bytes, 0);
            } else {
                self.scratch[..zero_bytes].fill(0);
            }
            self.file
                .write_all(&self.scratch[..zero_bytes])
                .map_err(|e| DspError::Io(format!("{}: {e}", self.path.display())))?;
            self.samples += gap;
        }

        // Transpose channel-major [channels, samples] -> sample-major [samples, channels]
        let channels = self.layout.channel_count();
        let bps = self.layout.format.bytes();
        let n = block.samples;
        let total_bytes = n * frame_bytes;
        if self.scratch.len() < total_bytes {
            self.scratch.resize(total_bytes, 0);
        }
        let ch_stride = n * bps;
        for s in 0..n {
            let frame_off = s * frame_bytes;
            for c in 0..channels {
                let src_off = c * ch_stride + s * bps;
                let dst_off = frame_off + c * bps;
                self.scratch[dst_off..dst_off + bps].copy_from_slice(&block.data[src_off..src_off + bps]);
            }
        }
        self.file
            .write_all(&self.scratch[..total_bytes])
            .map_err(|e| DspError::Io(format!("{}: {e}", self.path.display())))?;
        self.samples += n as u64;

        let row = [block.first_sample, block.source_time_ns, block.received_unix_ns, block.lost_before.max(gap)];
        serde_json::to_writer(&mut self.blocks_file, &row)
            .map_err(|e| DspError::Io(format!("{}: {e}", self.path.display())))?;
        self.blocks_file.write_all(b"\n").map_err(|e| DspError::Io(format!("{}: {e}", self.path.display())))?;

        if self.last_flush.elapsed() >= FLUSH_INTERVAL {
            self.flush_and_update_meta(true)?;
        }
        Ok(())
    }

    fn flush_and_update_meta(&mut self, live: bool) -> DspResult<()> {
        self.file.flush().map_err(|e| DspError::Io(format!("{}: {e}", self.path.display())))?;
        self.blocks_file.flush().map_err(|e| DspError::Io(format!("{}: {e}", self.path.display())))?;
        let meta = RawBinMeta {
            source: self.layout.name.clone(),
            sample_rate_hz: self.layout.sample_rate.rate_hz(),
            channels: self.layout.channels.clone(),
            format: self.layout.format,
            samples: self.samples,
            live,
        };
        meta.write(&self.path)?;
        self.last_flush = Instant::now();
        Ok(())
    }

    /// Flushes and fsyncs `raw.bin` and marks the sidecar metadata finished (`live = false`).
    pub fn finish(mut self) -> DspResult<u64> {
        self.flush_and_update_meta(false)?;
        self.file.get_ref().sync_data().map_err(|e| DspError::Io(format!("{}: {e}", self.path.display())))?;
        self.blocks_file.get_ref().sync_data().map_err(|e| DspError::Io(format!("{}: {e}", self.path.display())))?;
        Ok(self.samples)
    }

    /// Returns the number of complete sample frames currently on disk in `bin_path`
    /// (works even after an unclean crash without needing a clean `finish`).
    pub fn samples_on_disk(bin_path: &Path, layout: &LiveLayout) -> DspResult<u64> {
        let len = std::fs::metadata(bin_path)
            .map_err(|e| DspError::Io(format!("{}: {e}", bin_path.display())))?
            .len();
        let frame_bytes = layout.frame_bytes() as u64;
        if frame_bytes == 0 {
            return Ok(0);
        }
        Ok(len / frame_bytes)
    }

    /// Lock-free positional read of `channels` over `range` from a growing or completed `raw.bin`,
    /// returning scaled `f32` values in channel-major order (`channels.len() × range.len()`).
    pub fn read_range(
        bin_path: &Path,
        layout: &LiveLayout,
        channels: &[usize],
        range: Range<u64>,
    ) -> DspResult<Vec<f32>> {
        if range.start >= range.end || channels.is_empty() {
            return Ok(Vec::new());
        }
        let n = (range.end - range.start) as usize;
        let frame_bytes = layout.frame_bytes();
        let bps = layout.format.bytes();
        let offset = range.start * frame_bytes as u64;
        let byte_len = n * frame_bytes;
        let mut raw = vec![0u8; byte_len];

        let file = File::open(bin_path).map_err(|e| DspError::Io(format!("{}: {e}", bin_path.display())))?;
        read_exact_at_compat(&file, &mut raw, offset)
            .map_err(|e| DspError::Io(format!("{}: pread at byte {offset}: {e}", bin_path.display())))?;

        // De-interleave only the requested channels into contiguous channel buffers, then decode
        let mut out = vec![0.0f32; channels.len() * n];
        let mut ch_buf = vec![0u8; n * bps];
        for (out_idx, &ch) in channels.iter().enumerate() {
            if ch >= layout.channel_count() {
                return Err(DspError::InvalidConfig(format!(
                    "channel {ch} out of range ({} channels)",
                    layout.channel_count()
                )));
            }
            for s in 0..n {
                let src_off = s * frame_bytes + ch * bps;
                let dst_off = s * bps;
                ch_buf[dst_off..dst_off + bps].copy_from_slice(&raw[src_off..src_off + bps]);
            }
            let info = &layout.channels[ch];
            layout.format.decode(&ch_buf, &mut out[out_idx * n..(out_idx + 1) * n], info.gain, info.offset);
        }
        Ok(out)
    }
}

#[cfg(unix)]
fn read_exact_at_compat(file: &File, buf: &mut [u8], offset: u64) -> std::io::Result<()> {
    use std::os::unix::fs::FileExt;
    file.read_exact_at(buf, offset)
}

#[cfg(not(unix))]
fn read_exact_at_compat(file: &File, buf: &mut [u8], offset: u64) -> std::io::Result<()> {
    use std::io::{Read, Seek, SeekFrom};
    let mut f = file.try_clone()?;
    f.seek(SeekFrom::Start(offset))?;
    f.read_exact(buf)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::live::{Generator, GeneratorParams, LiveSource};

    #[test]
    fn appends_all_dtypes_and_supports_concurrent_pread_while_open() {
        for format in [SampleFormat::I16, SampleFormat::I32, SampleFormat::F16, SampleFormat::F32, SampleFormat::F64] {
            let dir = std::env::temp_dir().join(format!("dspk_raw_bin_{:?}_{}", format, std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            let params = GeneratorParams { channels: 3, sample_rate_hz: 1000.0, format, ..Default::default() };
            let generator = Generator::new("gen", &params).unwrap();
            let layout = generator.layout().clone();
            let path = dir.join(RAW_BIN);

            let mut writer = RawBinWriter::create(&path, &layout, true).unwrap();
            let b0 = generator.block_at(0, 10).unwrap();
            let mut b1 = generator.block_at(15, 10).unwrap(); // 10..15 gap
            b1.lost_before = 5;
            writer.push(&b0).unwrap();
            writer.push(&b1).unwrap();
            writer.flush_and_update_meta(true).unwrap();

            // Concurrent read while writer is still open!
            let mid = RawBinWriter::read_range(&path, &layout, &[0, 2], 0..25).unwrap();
            let b0_f32 = b0.to_f32(&layout);
            for s in 0..10 {
                assert_eq!(mid[s], b0_f32[s], "ch0 sample {s} ({format:?})");
                assert_eq!(mid[25 + s], b0_f32[2 * 10 + s], "ch2 sample {s} ({format:?})");
            }
            // Gap 10..15 must be zero
            assert!(mid[10..15].iter().all(|&v| v == 0.0), "gap is zeros");

            assert_eq!(writer.finish().unwrap(), 25);
            assert_eq!(RawBinWriter::samples_on_disk(&path, &layout).unwrap(), 25);
            let meta = RawBinMeta::read(&path).unwrap();
            assert_eq!(meta.samples, 25);
            assert!(!meta.live);
            let _ = std::fs::remove_dir_all(&dir);
        }
    }
}
