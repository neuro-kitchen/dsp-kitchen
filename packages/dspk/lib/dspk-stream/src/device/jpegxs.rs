//! Pure-Rust ISO/IEC 21122 JPEG XS sub-millisecond line-based wavelet codec wrapper.
//!
//! Powered by `oxideav-jpegxs` (`default-features = false`, pure Rust + `std` only).
//! Encodes and decodes independent spatial slices without inter-frame GOP buffering, making it
//! ideal for <1 ms glass-to-glass camera pipelines and slice-isolated QUIC Datagram transport.

use std::time::Instant;

use anyhow::{Context, Result};
use oxideav_jpegxs::{EncodeOptions, decode_rgb8, encode_rgb8};

/// Configuration profile for JPEG XS live camera encoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct JpegXsProfile {
    pub width: u32,
    pub height: u32,
    /// Quantization step (0 = near-lossless, 2 = visually lossless mezzanine, 4 = higher ratio).
    pub quantization: u8,
}

impl Default for JpegXsProfile {
    fn default() -> Self {
        Self { width: 400, height: 450, quantization: 2 }
    }
}

/// Result of a round-trip JPEG XS encode/decode benchmark.
#[derive(Debug, Clone, PartialEq)]
pub struct CodecBenchReport {
    pub width: u32,
    pub height: u32,
    pub quantization: u8,
    pub raw_bytes: usize,
    pub encoded_bytes: usize,
    pub compression_ratio: f64,
    pub encode_us: u64,
    pub decode_us: u64,
    pub psnr_db: f64,
}

/// Pure-Rust ISO/IEC 21122 JPEG XS encoder/decoder.
#[derive(Debug, Clone, Copy)]
pub struct JpegXsCodec {
    profile: JpegXsProfile,
}

impl JpegXsCodec {
    pub fn new(profile: JpegXsProfile) -> Self {
        Self { profile }
    }

    pub fn profile(&self) -> JpegXsProfile {
        self.profile
    }

    /// Encodes an RGB8 buffer (`width * height * 3` bytes) into a bare ISO/IEC 21122-1 codestream.
    pub fn encode_rgb8(&self, rgb: &[u8]) -> Result<Vec<u8>> {
        let opts = EncodeOptions::default().with_quantization(self.profile.quantization);
        encode_rgb8(self.profile.width, self.profile.height, rgb, &opts)
            .map_err(|e| anyhow::anyhow!("jpeg-xs encode: {e}"))
    }

    /// Decodes a bare ISO/IEC 21122-1 codestream (or `.jxs`) back into `(width, height, rgb8)`.
    pub fn decode_rgb8(bitstream: &[u8]) -> Result<(u32, u32, Vec<u8>)> {
        let img = decode_rgb8(bitstream).map_err(|e| anyhow::anyhow!("jpeg-xs decode: {e}"))?;
        Ok((img.width, img.height, img.data))
    }

    /// Runs a synthetic multi-frame round-trip benchmark measuring encode µs, decode µs,
    /// compression ratio, and PSNR (dB).
    pub fn benchmark(&self, frames: usize) -> Result<CodecBenchReport> {
        let n = frames.max(1);
        let (w, h) = (self.profile.width, self.profile.height);
        let raw = synthetic_camera_rgb8(w, h);
        let mut enc_total_us = 0u64;
        let mut dec_total_us = 0u64;
        let mut last_encoded = Vec::new();
        let mut last_decoded = Vec::new();

        for _ in 0..n {
            let t0 = Instant::now();
            let encoded = self.encode_rgb8(&raw).context("bench encode")?;
            enc_total_us += t0.elapsed().as_micros() as u64;

            let t1 = Instant::now();
            let (dw, dh, decoded) = Self::decode_rgb8(&encoded).context("bench decode")?;
            dec_total_us += t1.elapsed().as_micros() as u64;
            anyhow::ensure!(dw == w && dh == h, "dimension mismatch: got {dw}x{dh}, expected {w}x{h}");

            last_encoded = encoded;
            last_decoded = decoded;
        }

        let psnr_db = compute_psnr_rgb8(&raw, &last_decoded);
        let raw_bytes = raw.len();
        let encoded_bytes = last_encoded.len().max(1);
        Ok(CodecBenchReport {
            width: w,
            height: h,
            quantization: self.profile.quantization,
            raw_bytes,
            encoded_bytes,
            compression_ratio: raw_bytes as f64 / encoded_bytes as f64,
            encode_us: enc_total_us / n as u64,
            decode_us: dec_total_us / n as u64,
            psnr_db,
        })
    }
}

/// Generates a realistic smooth-gradient + high-frequency-edge synthetic RGB8 test frame.
pub fn synthetic_camera_rgb8(width: u32, height: u32) -> Vec<u8> {
    let mut rgb = Vec::with_capacity((width * height * 3) as usize);
    for y in 0..height {
        for x in 0..width {
            let r = ((x * 255) / width.max(1)) as u8;
            let g = ((y * 255) / height.max(1)) as u8;
            let b = (((x ^ y) & 0x3f) * 4) as u8;
            rgb.push(r);
            rgb.push(g);
            rgb.push(b);
        }
    }
    rgb
}

fn compute_psnr_rgb8(orig: &[u8], recon: &[u8]) -> f64 {
    if orig.len() != recon.len() || orig.is_empty() {
        return 0.0;
    }
    let mse: f64 = orig
        .iter()
        .zip(recon.iter())
        .map(|(&a, &b)| {
            let d = f64::from(a) - f64::from(b);
            d * d
        })
        .sum::<f64>()
        / orig.len() as f64;
    if mse <= 1e-12 {
        return 99.9;
    }
    10.0 * ((255.0 * 255.0) / mse).log10()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jpegxs_roundtrip_camera_frame() {
        let codec = JpegXsCodec::new(JpegXsProfile { width: 400, height: 450, quantization: 2 });
        let report = codec.benchmark(3).unwrap();
        assert!(report.compression_ratio > 1.5, "expected compression >1.5x, got {:.2}x", report.compression_ratio);
        assert!(report.psnr_db > 30.0, "expected PSNR >30 dB, got {:.2} dB", report.psnr_db);
    }
}
