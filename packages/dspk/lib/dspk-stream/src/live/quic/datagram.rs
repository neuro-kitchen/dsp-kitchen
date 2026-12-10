//! RFC 9221 QUIC Datagram framing & bounded reassembly for zero-HOL-blocking live taps.
//!
//! Each datagram carries a fixed 40-byte little-endian header followed by a raw slice of
//! `TapFrame.data`. Multi-slice frames are reassembled in O(1) per slice and incomplete frames
//! older than `deadline_ms` are evicted so memory stays strictly bounded.

use std::collections::HashMap;
use std::time::{Duration, Instant};

use crate::live::wire;

pub const DATAGRAM_HEADER_BYTES: usize = 40;
pub const FLAG_KEYFRAME: u16 = 1 << 0;

/// Fixed 40-byte little-endian header prepended to every QUIC datagram slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DatagramHeader {
    pub tap_id: u16,
    pub flags: u16,
    pub sequence: u32,
    pub first_sample: u64,
    pub count: u32,
    pub slice_idx: u16,
    pub slice_count: u16,
    pub source_time_ns: u64,
    pub sent_unix_ns: u64,
}

impl DatagramHeader {
    pub fn encode(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.tap_id.to_le_bytes());
        out.extend_from_slice(&self.flags.to_le_bytes());
        out.extend_from_slice(&self.sequence.to_le_bytes());
        out.extend_from_slice(&self.first_sample.to_le_bytes());
        out.extend_from_slice(&self.count.to_le_bytes());
        out.extend_from_slice(&self.slice_idx.to_le_bytes());
        out.extend_from_slice(&self.slice_count.to_le_bytes());
        out.extend_from_slice(&self.source_time_ns.to_le_bytes());
        out.extend_from_slice(&self.sent_unix_ns.to_le_bytes());
    }

    pub fn decode(buf: &[u8]) -> Option<(Self, &[u8])> {
        if buf.len() < DATAGRAM_HEADER_BYTES {
            return None;
        }
        let tap_id = u16::from_le_bytes([buf[0], buf[1]]);
        let flags = u16::from_le_bytes([buf[2], buf[3]]);
        let sequence = u32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]);
        let first_sample = u64::from_le_bytes(buf[8..16].try_into().ok()?);
        let count = u32::from_le_bytes(buf[16..20].try_into().ok()?);
        let slice_idx = u16::from_le_bytes([buf[20], buf[21]]);
        let slice_count = u16::from_le_bytes([buf[22], buf[23]]);
        let source_time_ns = u64::from_le_bytes(buf[24..32].try_into().ok()?);
        let sent_unix_ns = u64::from_le_bytes(buf[32..40].try_into().ok()?);
        Some((
            Self { tap_id, flags, sequence, first_sample, count, slice_idx, slice_count, source_time_ns, sent_unix_ns },
            &buf[DATAGRAM_HEADER_BYTES..],
        ))
    }
}

/// Reusable scratch slab for zero-churn QUIC datagram fragmentation on the hot send path.
#[derive(Default)]
pub struct DatagramSlab {
    buf: Vec<u8>,
}

impl DatagramSlab {
    pub fn with_capacity(cap: usize) -> Self {
        Self { buf: Vec::with_capacity(cap) }
    }

    /// Encodes each MTU-safe slice of `frame` into the reusable scratch buffer and invokes `emit`.
    pub fn fragment_each<F>(&mut self, tap_id: u16, frame: &wire::TapFrame, max_dgram: usize, mut emit: F)
    where
        F: FnMut(&[u8]) -> bool,
    {
        let max_payload = max_dgram.saturating_sub(DATAGRAM_HEADER_BYTES).max(64);
        let total = frame.data.len();
        let slice_count = total.div_ceil(max_payload).max(1).min(u16::MAX as usize) as u16;
        let flags = if frame.keyframe { FLAG_KEYFRAME } else { 0 };
        for idx in 0..slice_count {
            let start = idx as usize * max_payload;
            let end = (start + max_payload).min(total);
            let slice = if start < total { &frame.data[start..end] } else { &[] };
            self.buf.clear();
            let hdr = DatagramHeader {
                tap_id,
                flags,
                sequence: frame.sequence as u32,
                first_sample: frame.first_sample,
                count: frame.count,
                slice_idx: idx,
                slice_count,
                source_time_ns: frame.source_time_ns,
                sent_unix_ns: frame.sent_unix_ns,
            };
            hdr.encode(&mut self.buf);
            self.buf.extend_from_slice(slice);
            if !emit(&self.buf) {
                break;
            }
        }
    }
}

/// Fragments one `TapFrame` into MTU-safe QUIC datagram payloads (`max_dgram` >= 64 bytes).
pub fn fragment_frame(tap_id: u16, frame: &wire::TapFrame, max_dgram: usize) -> Vec<Vec<u8>> {
    let max_payload = max_dgram.saturating_sub(DATAGRAM_HEADER_BYTES).max(64);
    let total = frame.data.len();
    let slice_count = total.div_ceil(max_payload).max(1).min(u16::MAX as usize) as u16;
    let flags = if frame.keyframe { FLAG_KEYFRAME } else { 0 };
    let mut out = Vec::with_capacity(slice_count as usize);
    for idx in 0..slice_count {
        let start = idx as usize * max_payload;
        let end = (start + max_payload).min(total);
        let slice = if start < total { &frame.data[start..end] } else { &[] };
        let hdr = DatagramHeader {
            tap_id,
            flags,
            sequence: frame.sequence as u32,
            first_sample: frame.first_sample,
            count: frame.count,
            slice_idx: idx,
            slice_count,
            source_time_ns: frame.source_time_ns,
            sent_unix_ns: frame.sent_unix_ns,
        };
        let mut pkt = Vec::with_capacity(DATAGRAM_HEADER_BYTES + slice.len());
        hdr.encode(&mut pkt);
        pkt.extend_from_slice(slice);
        out.push(pkt);
    }
    out
}

struct PartialFrame {
    hdr: DatagramHeader,
    slices: Vec<Option<Vec<u8>>>,
    received: usize,
    created: Instant,
}

/// Bounded reassembler for fragmented QUIC datagram frames.
pub struct DatagramReassembler {
    tap_id: u16,
    deadline: Duration,
    max_inflight: usize,
    inflight: HashMap<u32, PartialFrame>,
    pub expired_frames: u64,
}

impl DatagramReassembler {
    pub fn new(tap_id: u16, deadline_ms: u32) -> Self {
        let ms = if deadline_ms == 0 { 50 } else { deadline_ms };
        Self {
            tap_id,
            deadline: Duration::from_millis(u64::from(ms)),
            max_inflight: 64,
            inflight: HashMap::new(),
            expired_frames: 0,
        }
    }

    /// Feeds one raw QUIC datagram. Returns `Some(TapFrame)` when a frame completes.
    pub fn push(&mut self, datagram: &[u8]) -> Option<wire::TapFrame> {
        let (hdr, payload) = DatagramHeader::decode(datagram)?;
        if hdr.tap_id != self.tap_id || hdr.slice_count == 0 || hdr.slice_idx >= hdr.slice_count {
            return None;
        }
        // Fast path: single-datagram frame (no map lookup or allocation overhead).
        if hdr.slice_count == 1 {
            return Some(wire::TapFrame {
                tap: u32::from(hdr.tap_id),
                sequence: u64::from(hdr.sequence),
                first_sample: hdr.first_sample,
                count: hdr.count,
                source_time_ns: hdr.source_time_ns,
                sent_unix_ns: hdr.sent_unix_ns,
                lost_before: 0,
                data: payload.to_vec(),
                keyframe: (hdr.flags & FLAG_KEYFRAME) != 0,
            });
        }

        let now = Instant::now();
        // Evict stale incomplete frames so memory stays strictly bounded.
        let before = self.inflight.len();
        self.inflight.retain(|_, p| now.duration_since(p.created) <= self.deadline);
        self.expired_frames += (before - self.inflight.len()) as u64;

        if self.inflight.len() >= self.max_inflight && !self.inflight.contains_key(&hdr.sequence) {
            if let Some(&oldest_seq) = self.inflight.iter().min_by_key(|(_, p)| p.created).map(|(k, _)| k) {
                self.inflight.remove(&oldest_seq);
                self.expired_frames += 1;
            }
        }

        let entry = self.inflight.entry(hdr.sequence).or_insert_with(|| PartialFrame {
            hdr,
            slices: vec![None; hdr.slice_count as usize],
            received: 0,
            created: now,
        });
        let idx = hdr.slice_idx as usize;
        if idx < entry.slices.len() && entry.slices[idx].is_none() {
            entry.slices[idx] = Some(payload.to_vec());
            entry.received += 1;
        }
        if entry.received == entry.slices.len() {
            let done = self.inflight.remove(&hdr.sequence)?;
            let total_len: usize = done.slices.iter().map(|s| s.as_ref().map_or(0, Vec::len)).sum();
            let mut data = Vec::with_capacity(total_len);
            for s in done.slices.into_iter().flatten() {
                data.extend_from_slice(&s);
            }
            return Some(wire::TapFrame {
                tap: u32::from(done.hdr.tap_id),
                sequence: u64::from(done.hdr.sequence),
                first_sample: done.hdr.first_sample,
                count: done.hdr.count,
                source_time_ns: done.hdr.source_time_ns,
                sent_unix_ns: done.hdr.sent_unix_ns,
                lost_before: 0,
                data,
                keyframe: (done.hdr.flags & FLAG_KEYFRAME) != 0,
            });
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_single_and_fragmented_out_of_order() {
        let frame = wire::TapFrame {
            tap: 0,
            sequence: 42,
            first_sample: 999,
            count: 1,
            source_time_ns: 123_456,
            sent_unix_ns: 789_000,
            lost_before: 0,
            data: (0..2500).map(|i| (i % 251) as u8).collect(),
            keyframe: true,
        };
        let mut pkts = fragment_frame(7, &frame, 1000);
        assert_eq!(pkts.len(), 3);
        // Deliver out of order: 2, 0, 1
        let mut reasm = DatagramReassembler::new(7, 100);
        assert!(reasm.push(&pkts[2]).is_none());
        assert!(reasm.push(&pkts[0]).is_none());
        let rebuilt = reasm.push(&pkts[1]).expect("frame completes on final slice");
        assert_eq!(rebuilt.sequence, 42);
        assert_eq!(rebuilt.first_sample, 999);
        assert!(rebuilt.keyframe);
        assert_eq!(rebuilt.data, frame.data);

        // Single-packet fast path
        pkts.clear();
        let small = wire::TapFrame { data: vec![1, 2, 3, 4], ..frame };
        let one = fragment_frame(7, &small, 1200);
        assert_eq!(one.len(), 1);
        let got = reasm.push(&one[0]).unwrap();
        assert_eq!(got.data, vec![1, 2, 3, 4]);
    }
}
