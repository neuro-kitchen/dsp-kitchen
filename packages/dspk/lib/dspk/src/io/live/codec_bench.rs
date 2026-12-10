//! Lossless electrophysiology / multichannel timeseries codec benchmarks (MTSCOMP temporal delta,
//! 2nd-order delta, byte-shuffle, and raw deflate baseline) with exact bit-for-bit verification.

use std::io::{Read, Write};
use std::time::Instant;

use flate2::Compression;
use flate2::read::ZlibDecoder;
use flate2::write::ZlibEncoder;

/// Lossless int16 timeseries compression strategies evaluated for `dsp-kitchen live`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LosslessCodec {
    /// Plain zlib/deflate on raw int16 bytes (baseline).
    RawDeflate,
    /// IBL MTSCOMP-style: per-channel temporal first-difference + zigzag + zlib.
    MtscompDelta,
    /// Per-channel second-order temporal difference + zigzag + zlib.
    Delta2Deflate,
    /// High-byte / low-byte plane shuffle + zlib.
    ByteShuffleDeflate,
}

impl LosslessCodec {
    pub const ALL: [Self; 4] = [Self::RawDeflate, Self::MtscompDelta, Self::Delta2Deflate, Self::ByteShuffleDeflate];

    pub fn name(self) -> &'static str {
        match self {
            Self::RawDeflate => "raw-deflate",
            Self::MtscompDelta => "mtscomp-delta",
            Self::Delta2Deflate => "delta2-deflate",
            Self::ByteShuffleDeflate => "byte-shuffle-deflate",
        }
    }
}

/// Measured lossless compression result for one codec.
#[derive(Debug, Clone)]
pub struct CodecBenchResult {
    pub codec: LosslessCodec,
    pub raw_bytes: usize,
    pub compressed_bytes: usize,
    pub ratio: f64,
    pub encode_ms: f64,
    pub decode_ms: f64,
}

#[inline]
fn zigzag_i16(v: i16) -> u16 {
    ((v << 1) ^ (v >> 15)) as u16
}

#[inline]
fn unzigzag_i16(u: u16) -> i16 {
    ((u >> 1) as i16) ^ -((u & 1) as i16)
}

/// Encodes channel-major `i16` samples (`channels × samples`) losslessly using `codec`.
pub fn encode_i16(codec: LosslessCodec, channels: usize, samples: usize, data: &[i16]) -> Vec<u8> {
    assert_eq!(data.len(), channels * samples);
    let mut transformed = Vec::with_capacity(data.len() * 2);
    match codec {
        LosslessCodec::RawDeflate => {
            for &v in data {
                transformed.extend_from_slice(&v.to_le_bytes());
            }
        }
        LosslessCodec::MtscompDelta => {
            for c in 0..channels {
                let row = &data[c * samples..(c + 1) * samples];
                let mut prev = 0i16;
                for &v in row {
                    let d = v.wrapping_sub(prev);
                    prev = v;
                    transformed.extend_from_slice(&zigzag_i16(d).to_le_bytes());
                }
            }
        }
        LosslessCodec::Delta2Deflate => {
            for c in 0..channels {
                let row = &data[c * samples..(c + 1) * samples];
                let (mut p1, mut p2) = (0i16, 0i16);
                for &v in row {
                    let pred = p1.wrapping_mul(2).wrapping_sub(p2);
                    let d = v.wrapping_sub(pred);
                    p2 = p1;
                    p1 = v;
                    transformed.extend_from_slice(&zigzag_i16(d).to_le_bytes());
                }
            }
        }
        LosslessCodec::ByteShuffleDeflate => {
            for &v in data {
                transformed.push((v & 0xff) as u8);
            }
            for &v in data {
                transformed.push(((v as u16) >> 8) as u8);
            }
        }
    }
    let mut enc = ZlibEncoder::new(Vec::new(), Compression::fast());
    enc.write_all(&transformed).expect("zlib encode");
    enc.finish().expect("zlib finish")
}

/// Decodes `encoded` back to exact bit-for-bit channel-major `i16` samples.
pub fn decode_i16(codec: LosslessCodec, channels: usize, samples: usize, encoded: &[u8]) -> Vec<i16> {
    let mut raw = Vec::with_capacity(channels * samples * 2);
    ZlibDecoder::new(encoded).read_to_end(&mut raw).expect("zlib decode");
    let mut out = vec![0i16; channels * samples];
    match codec {
        LosslessCodec::RawDeflate => {
            for (dst, chunk) in out.iter_mut().zip(raw.chunks_exact(2)) {
                *dst = i16::from_le_bytes([chunk[0], chunk[1]]);
            }
        }
        LosslessCodec::MtscompDelta => {
            for c in 0..channels {
                let mut prev = 0i16;
                for s in 0..samples {
                    let idx = (c * samples + s) * 2;
                    let d = unzigzag_i16(u16::from_le_bytes([raw[idx], raw[idx + 1]]));
                    prev = prev.wrapping_add(d);
                    out[c * samples + s] = prev;
                }
            }
        }
        LosslessCodec::Delta2Deflate => {
            for c in 0..channels {
                let (mut p1, mut p2) = (0i16, 0i16);
                for s in 0..samples {
                    let idx = (c * samples + s) * 2;
                    let d = unzigzag_i16(u16::from_le_bytes([raw[idx], raw[idx + 1]]));
                    let pred = p1.wrapping_mul(2).wrapping_sub(p2);
                    let v = pred.wrapping_add(d);
                    p2 = p1;
                    p1 = v;
                    out[c * samples + s] = v;
                }
            }
        }
        LosslessCodec::ByteShuffleDeflate => {
            let n = channels * samples;
            for i in 0..n {
                out[i] = i16::from_le_bytes([raw[i], raw[n + i]]);
            }
        }
    }
    out
}

/// Benchmarks all lossless codecs on `data`, asserting exact bit-for-bit round-trip fidelity.
pub fn benchmark_all(channels: usize, samples: usize, data: &[i16]) -> Vec<CodecBenchResult> {
    let raw_bytes = data.len() * 2;
    LosslessCodec::ALL
        .into_iter()
        .map(|codec| {
            let t0 = Instant::now();
            let enc = encode_i16(codec, channels, samples, data);
            let encode_ms = t0.elapsed().as_secs_f64() * 1000.0;

            let t1 = Instant::now();
            let dec = decode_i16(codec, channels, samples, &enc);
            let decode_ms = t1.elapsed().as_secs_f64() * 1000.0;
            assert_eq!(dec, data, "codec {} must be 100% bit-for-bit lossless", codec.name());

            CodecBenchResult {
                codec,
                raw_bytes,
                compressed_bytes: enc.len(),
                ratio: raw_bytes as f64 / enc.len().max(1) as f64,
                encode_ms,
                decode_ms,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::live::{Generator, GeneratorParams};

    #[test]
    fn all_lossless_codecs_round_trip_and_mtscomp_beats_raw() {
        let params = GeneratorParams { channels: 16, sample_rate_hz: 30_000.0, ..Default::default() };
        let generator = Generator::new("gen", &params).unwrap();
        let block = generator.block_at(0, 4096).unwrap();
        let i16_data: Vec<i16> = block.data.chunks_exact(2).map(|b| i16::from_le_bytes([b[0], b[1]])).collect();

        let results = benchmark_all(16, 4096, &i16_data);
        let raw = results.iter().find(|r| r.codec == LosslessCodec::RawDeflate).unwrap();
        let mts = results.iter().find(|r| r.codec == LosslessCodec::MtscompDelta).unwrap();
        assert!(
            mts.ratio >= raw.ratio,
            "MTSCOMP delta ({:.2}x) should beat raw deflate ({:.2}x)",
            mts.ratio,
            raw.ratio
        );
    }
}
