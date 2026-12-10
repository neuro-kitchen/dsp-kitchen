//! Zero-transcode H.264 Annex-B video replay source for `dspk-device`.
//!
//! Demuxes H.264 access units directly from an MP4 container (`mp4 = "0.14.0"`), prepending
//! Annex-B SPS/PPS parameter sets before every IDR keyframe so late-joining QUIC subscribers
//! decode cleanly without waiting for a restart. Paces frames by their exact MP4 PTS timestamps.

use std::collections::HashSet;
use std::fs::File;
use std::io::BufReader;
use std::path::{Path, PathBuf};

use dspk_ops::base::{DspError, DspResult};
use mp4::{MediaType, Mp4Reader, TrackType};

/// Metadata of a demuxed H.264 video stream.
#[derive(Debug, Clone, PartialEq)]
pub struct VideoStreamMeta {
    pub name: String,
    pub path: PathBuf,
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    pub frame_count: u32,
    pub codec: String,
}

/// One compressed H.264 Annex-B access unit ready for wire transmission (`TAP_KIND_VIDEO`).
#[derive(Debug, Clone)]
pub struct AnnexBFrame {
    /// Monotonic frame counter across the run (increases even when looped).
    pub index: u64,
    /// Presentation timestamp on the run clock, in nanoseconds.
    pub pts_ns: u64,
    /// True if this frame is a random-access IDR keyframe (SPS/PPS already prepended).
    pub keyframe: bool,
    /// Raw Annex-B byte payload (`00 00 00 01 ...`).
    pub bytes: Vec<u8>,
}

/// Demuxes H.264 MP4 frames into Annex-B access units paced at their original PTS timestamps.
pub struct Mp4AnnexBSource {
    meta: VideoStreamMeta,
    reader: Mp4Reader<BufReader<File>>,
    track_id: u32,
    /// Annex-B SPS + PPS NAL units prepended to every keyframe.
    params: Vec<u8>,
    length_size: usize,
    /// PTS in nanoseconds for each 0-based sample in one pass of the file.
    pts_ns: Vec<u64>,
    /// Total duration of one pass in nanoseconds (for seamless looping).
    duration_ns: u64,
    /// 1-based sample indices that are sync/IDR keyframes.
    keyframes: HashSet<u32>,
    looped: bool,
    /// Next 0-based sample index inside the current pass.
    cursor: u32,
    /// Monotonic frame counter emitted so far.
    emitted: u64,
    /// Accumulated loop offset in nanoseconds.
    loop_offset_ns: u64,
}

impl Mp4AnnexBSource {
    pub fn open(name: impl Into<String>, path: &Path, looped: bool) -> DspResult<Self> {
        let name = name.into();
        let file = File::open(path).map_err(|e| DspError::Io(format!("video {name}: {}: {e}", path.display())))?;
        let size = file.metadata().map_err(|e| DspError::Io(format!("video {name}: {e}")))?.len();
        let reader = Mp4Reader::read_header(BufReader::new(file), size)
            .map_err(|e| DspError::Io(format!("video {name}: MP4 header: {e}")))?;

        let (track_id, track) = reader
            .tracks()
            .iter()
            .find(|(_, t)| t.track_type().is_ok_and(|k| k == TrackType::Video))
            .map(|(id, t)| (*id, t))
            .ok_or_else(|| DspError::InvalidConfig(format!("video {name}: no video track in {}", path.display())))?;

        let is_h264 = track.media_type().is_ok_and(|m| m == MediaType::H264);
        let stbl = &track.trak.mdia.minf.stbl;
        let (params, length_size, codec) = if is_h264 {
            let avc = stbl
                .stsd
                .avc1
                .as_ref()
                .ok_or_else(|| DspError::InvalidConfig(format!("video {name}: missing avc1 box")))?;
            let mut params = Vec::new();
            for nal in avc.avcc.sequence_parameter_sets.iter().chain(&avc.avcc.picture_parameter_sets) {
                params.extend_from_slice(&[0, 0, 0, 1]);
                params.extend_from_slice(&nal.bytes);
            }
            let length_size = (avc.avcc.length_size_minus_one as usize % 4) + 1;
            (params, length_size, "h264-annexb".to_string())
        } else {
            let codec_name = match track.media_type() {
                Ok(MediaType::H265) => "hevc",
                Ok(MediaType::VP9) => "vp9",
                _ => "mpeg4",
            };
            (Vec::new(), 0, codec_name.to_string())
        };

        let timescale = u64::from(track.timescale().max(1));
        let frame_count = track.sample_count();
        let mut pts_ns = Vec::with_capacity(frame_count as usize);
        let mut t_ticks = 0u64;
        for entry in &stbl.stts.entries {
            for _ in 0..entry.sample_count {
                pts_ns.push(((u128::from(t_ticks) * 1_000_000_000u128) / u128::from(timescale)) as u64);
                t_ticks += u64::from(entry.sample_delta);
            }
        }
        let duration_ns = ((u128::from(t_ticks.max(1)) * 1_000_000_000u128) / u128::from(timescale)) as u64;
        let fps = if duration_ns > 0 && frame_count > 0 {
            (f64::from(frame_count) * 1e9) / (duration_ns as f64)
        } else {
            30.0
        };

        let keyframes: HashSet<u32> = match &stbl.stss {
            Some(stss) => stss.entries.iter().copied().collect(),
            None => (1..=frame_count).collect(),
        };

        let meta = VideoStreamMeta {
            name,
            path: path.to_path_buf(),
            width: u32::from(track.width()),
            height: u32::from(track.height()),
            fps,
            frame_count,
            codec,
        };

        Ok(Self {
            meta,
            reader,
            track_id,
            params,
            length_size,
            pts_ns,
            duration_ns,
            keyframes,
            looped,
            cursor: 0,
            emitted: 0,
            loop_offset_ns: 0,
        })
    }

    pub fn meta(&self) -> &VideoStreamMeta {
        &self.meta
    }

    /// Reads the next compressed Annex-B frame (`None` when EOF and `!looped`).
    pub fn next_frame(&mut self) -> DspResult<Option<AnnexBFrame>> {
        if self.meta.frame_count == 0 {
            return Ok(None);
        }
        if self.cursor >= self.meta.frame_count {
            if !self.looped {
                return Ok(None);
            }
            self.cursor = 0;
            self.loop_offset_ns = self.loop_offset_ns.saturating_add(self.duration_ns);
        }

        let sample_id = self.cursor + 1; // mp4 crate uses 1-based sample indices
        let sample = self
            .reader
            .read_sample(self.track_id, sample_id)
            .map_err(|e| DspError::Io(format!("video {}: read sample {sample_id}: {e}", self.meta.name)))?
            .ok_or_else(|| DspError::Io(format!("video {}: missing sample {sample_id}", self.meta.name)))?;

        let keyframe = self.keyframes.contains(&sample_id) || sample.is_sync;
        let bytes = if self.length_size > 0 {
            let b = avcc_to_annex_b(&sample.bytes, self.length_size, if keyframe { &self.params } else { &[] });
            if b.is_empty() { sample.bytes.to_vec() } else { b }
        } else {
            sample.bytes.to_vec()
        };
        let pts_ns = self
            .loop_offset_ns
            .saturating_add(self.pts_ns.get(self.cursor as usize).copied().unwrap_or(0));

        let frame = AnnexBFrame { index: self.emitted, pts_ns, keyframe, bytes };
        self.cursor += 1;
        self.emitted += 1;
        Ok(Some(frame))
    }
}

/// Converts length-prefixed AVCC NAL units into Annex-B (`00 00 00 01` start codes),
/// optionally prepending parameter sets (SPS/PPS).
pub fn avcc_to_annex_b(data: &[u8], length_size: usize, prefix: &[u8]) -> Vec<u8> {
    let ls = length_size.clamp(1, 4);
    let mut out = Vec::with_capacity(prefix.len() + data.len() + 32);
    out.extend_from_slice(prefix);
    let mut i = 0usize;
    while i + ls <= data.len() {
        let len = data[i..i + ls].iter().fold(0usize, |acc, &b| (acc << 8) | b as usize);
        i += ls;
        if len == 0 || i + len > data.len() {
            break;
        }
        out.extend_from_slice(&[0, 0, 0, 1]);
        out.extend_from_slice(&data[i..i + len]);
        i += len;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn avcc_conversion_prepends_params_and_start_codes() {
        let params = [0, 0, 0, 1, 0x67, 0x42];
        // One 4-byte length-prefixed NAL of 3 bytes: [0x65, 0xAA, 0xBB]
        let avcc = [0, 0, 0, 3, 0x65, 0xAA, 0xBB];
        let out = avcc_to_annex_b(&avcc, 4, &params);
        assert_eq!(out, vec![0, 0, 0, 1, 0x67, 0x42, 0, 0, 0, 1, 0x65, 0xAA, 0xBB]);
    }

    #[test]
    fn opens_dataset_mp4_if_present() {
        let p = Path::new("/home/yezuss1/dev/rustProjects/neuro-kitchen/datasets/videos/media.0-45s.mp4");
        if !p.exists() {
            return;
        }
        let mut src = Mp4AnnexBSource::open("cam0", p, false).unwrap();
        let meta = src.meta().clone();
        assert!(meta.width > 0 && meta.height > 0);
        assert!(meta.frame_count > 100);
        assert!(meta.fps > 30.0);
        let f0 = src.next_frame().unwrap().unwrap();
        assert_eq!(f0.index, 0);
        assert!(f0.keyframe);
        assert!(!f0.bytes.is_empty());
    }
}
