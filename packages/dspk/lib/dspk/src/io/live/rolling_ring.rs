//! Bounded UI rolling buffer with an immutable-block Min/Max pyramid (`O(1)` eviction, zero
//! recalculation on deque pop).
//!
//! Solves the classic sliding-window Min/Max problem on a deque:
//! - Incoming samples are partitioned into fixed-size immutable blocks (`BLOCK_SAMPLES = 256`).
//! - Each block computes its per-channel `(min, max)` **once when it closes**; it never changes.
//! - Evicting the oldest block from the front of the `VecDeque` simply drops its summary in `O(1)`
//!   without ever rescanning or recalculating any remaining block.
//! - Any zoom level or visible range `[start, end)` merges only the block summaries (or raw samples
//!   when zoomed in below 1 block per pixel), guaranteeing no spike peak is ever missed (BinMax).

use std::collections::VecDeque;
use std::ops::Range;

/// Samples per immutable block in the rolling ring.
pub const BLOCK_SAMPLES: usize = 256;

/// One immutable time block holding raw `f32` samples (channel-major `[channels, len]`) plus its
/// precomputed per-channel `(min, max)` summary.
#[derive(Debug, Clone)]
struct RingBlock {
    first_sample: u64,
    len: usize,
    /// Channel-major `[channels * len]`.
    samples: Vec<f32>,
    /// Per-channel `(min, max)` computed once when the block closes.
    minmax: Vec<(f32, f32)>,
}

impl RingBlock {
    fn from_channel_major(first_sample: u64, channels: usize, len: usize, samples: Vec<f32>) -> Self {
        let mut minmax = Vec::with_capacity(channels);
        for c in 0..channels {
            let row = &samples[c * len..(c + 1) * len];
            let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
            for &v in row {
                if v < lo {
                    lo = v;
                }
                if v > hi {
                    hi = v;
                }
            }
            if !lo.is_finite() {
                (lo, hi) = (0.0, 0.0);
            }
            minmax.push((lo, hi));
        }
        Self { first_sample, len, samples, minmax }
    }

    fn end_sample(&self) -> u64 {
        self.first_sample + self.len as u64
    }
}

/// Bounded circular block ring for the UI's ephemeral rolling window.
#[derive(Debug, Clone)]
pub struct UiRollingRing {
    channels: usize,
    max_blocks: usize,
    blocks: VecDeque<RingBlock>,
    /// Partial block currently accumulating until it reaches `BLOCK_SAMPLES`.
    pending_first: u64,
    pending_len: usize,
    pending: Vec<Vec<f32>>,
    evicted_blocks: u64,
}

impl UiRollingRing {
    /// Creates a ring holding at least `capacity_samples` per channel.
    pub fn new(channels: usize, capacity_samples: usize) -> Self {
        let max_blocks = (capacity_samples / BLOCK_SAMPLES).max(2) + 1;
        Self {
            channels: channels.max(1),
            max_blocks,
            blocks: VecDeque::with_capacity(max_blocks),
            pending_first: 0,
            pending_len: 0,
            pending: (0..channels.max(1)).map(|_| Vec::with_capacity(BLOCK_SAMPLES)).collect(),
            evicted_blocks: 0,
        }
    }

    pub fn channels(&self) -> usize {
        self.channels
    }

    pub fn evicted_blocks(&self) -> u64 {
        self.evicted_blocks
    }

    /// Earliest sample still retained in the rolling ring.
    pub fn earliest_sample(&self) -> u64 {
        self.blocks.front().map_or(self.pending_first, |b| b.first_sample)
    }

    /// One past the newest sample pushed into the ring.
    pub fn head_sample(&self) -> u64 {
        if self.pending_len > 0 {
            self.pending_first + self.pending_len as u64
        } else {
            self.blocks.back().map_or(0, RingBlock::end_sample)
        }
    }

    /// Pushes channel-major `values` (`channels × samples`) starting at `first_sample`.
    /// When the ring exceeds `max_blocks`, evicts the oldest closed block in `O(1)` with zero
    /// recalculation of remaining blocks.
    pub fn push_f32(&mut self, first_sample: u64, samples: usize, values: &[f32]) {
        if samples == 0 || values.len() < self.channels * samples {
            return;
        }
        if self.pending_len == 0 && self.blocks.is_empty() {
            self.pending_first = first_sample;
        } else if self.pending_len == 0 {
            self.pending_first = first_sample;
        }

        let mut offset = 0usize;
        while offset < samples {
            let take = (BLOCK_SAMPLES - self.pending_len).min(samples - offset);
            for c in 0..self.channels {
                let src = &values[c * samples + offset..c * samples + offset + take];
                self.pending[c].extend_from_slice(src);
            }
            self.pending_len += take;
            offset += take;

            if self.pending_len == BLOCK_SAMPLES {
                let mut flat = Vec::with_capacity(self.channels * BLOCK_SAMPLES);
                for c in 0..self.channels {
                    flat.extend_from_slice(&self.pending[c]);
                    self.pending[c].clear();
                }
                let blk = RingBlock::from_channel_major(self.pending_first, self.channels, BLOCK_SAMPLES, flat);
                self.blocks.push_back(blk);
                while self.blocks.len() > self.max_blocks {
                    self.blocks.pop_front(); // O(1) eviction — zero recalculation!
                    self.evicted_blocks += 1;
                }
                self.pending_first += BLOCK_SAMPLES as u64;
                self.pending_len = 0;
            }
        }
    }

    /// Computes BinMax `(min, max)` columns for `channels` over `range` at `width` screen columns.
    /// Uses precomputed immutable block summaries whenever a column spans >= 1 full block, and
    /// exact samples when zoomed in. Returns `channels.len() × width` `(min, max)` pairs.
    pub fn query_binmax(&self, channels: &[usize], range: Range<u64>, width: usize) -> Vec<(f32, f32)> {
        let width = width.max(1);
        let mut out = vec![(0.0f32, 0.0f32); channels.len() * width];
        if range.start >= range.end || channels.is_empty() {
            return out;
        }
        let span = (range.end - range.start) as f64;
        for col in 0..width {
            let c0 = range.start + ((col as f64 / width as f64) * span).floor() as u64;
            let c1 =
                (range.start + (((col + 1) as f64 / width as f64) * span).ceil() as u64).max(c0 + 1).min(range.end);
            for (ci, &ch) in channels.iter().enumerate() {
                if ch >= self.channels {
                    continue;
                }
                let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
                for blk in &self.blocks {
                    if blk.end_sample() <= c0 || blk.first_sample >= c1 {
                        continue;
                    }
                    if blk.first_sample >= c0 && blk.end_sample() <= c1 {
                        // Whole block inside column: O(1) precomputed summary!
                        let (blo, bhi) = blk.minmax[ch];
                        lo = lo.min(blo);
                        hi = hi.max(bhi);
                    } else {
                        let s0 = c0.saturating_sub(blk.first_sample) as usize;
                        let s1 = (c1 - blk.first_sample).min(blk.len as u64) as usize;
                        let row = &blk.samples[ch * blk.len..];
                        for &v in &row[s0..s1] {
                            lo = lo.min(v);
                            hi = hi.max(v);
                        }
                    }
                }
                if self.pending_len > 0 {
                    let p_end = self.pending_first + self.pending_len as u64;
                    if p_end > c0 && self.pending_first < c1 {
                        let s0 = c0.saturating_sub(self.pending_first) as usize;
                        let s1 = (c1 - self.pending_first).min(self.pending_len as u64) as usize;
                        for &v in &self.pending[ch][s0..s1] {
                            lo = lo.min(v);
                            hi = hi.max(v);
                        }
                    }
                }
                if lo.is_finite() {
                    out[ci * width + col] = (lo, hi);
                }
            }
        }
        out
    }

    /// Computes an amplitude histogram (Offline Op) for `channel` over `range` in `[min_uv, max_uv]`.
    pub fn amplitude_histogram(
        &self,
        channel: usize,
        range: Range<u64>,
        bins: usize,
        min_uv: f32,
        max_uv: f32,
    ) -> Vec<u32> {
        let mut counts = vec![0u32; bins.max(1)];
        if channel >= self.channels || range.start >= range.end || max_uv <= min_uv {
            return counts;
        }
        let scale = bins as f32 / (max_uv - min_uv);
        for blk in &self.blocks {
            if blk.end_sample() <= range.start || blk.first_sample >= range.end {
                continue;
            }
            let s0 = range.start.saturating_sub(blk.first_sample) as usize;
            let s1 = (range.end - blk.first_sample).min(blk.len as u64) as usize;
            let row = &blk.samples[channel * blk.len..];
            for &v in &row[s0..s1] {
                let idx = ((v - min_uv) * scale).floor() as isize;
                if idx >= 0 && (idx as usize) < bins {
                    counts[idx as usize] += 1;
                }
            }
        }
        counts
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn evicts_oldest_blocks_in_o1_and_preserves_spike_extrema() {
        let mut ring = UiRollingRing::new(2, BLOCK_SAMPLES * 4);
        // Push 10 blocks (2560 samples) — ring keeps last 5 blocks, evicts 5 in O(1)
        for b in 0..10u64 {
            let mut vals = vec![1.0f32; 2 * BLOCK_SAMPLES];
            // Inject a sharp spike peak on ch 0 in block 8
            if b == 8 {
                vals[42] = -95.0;
                vals[43] = 45.0;
            }
            ring.push_f32(b * BLOCK_SAMPLES as u64, BLOCK_SAMPLES, &vals);
        }
        assert!(ring.evicted_blocks() >= 5);
        let head = ring.head_sample();
        let cols = ring.query_binmax(&[0], ring.earliest_sample()..head, 16);
        let min_all = cols.iter().map(|(lo, _)| *lo).fold(f32::INFINITY, f32::min);
        let max_all = cols.iter().map(|(_, hi)| *hi).fold(f32::NEG_INFINITY, f32::max);
        assert_eq!(min_all, -95.0, "BinMax must never lose a spike trough");
        assert_eq!(max_all, 45.0, "BinMax must never lose a spike peak");

        let hist = ring.amplitude_histogram(0, ring.earliest_sample()..head, 20, -100.0, 100.0);
        assert!(hist.iter().sum::<u32>() > 0);
    }
}
