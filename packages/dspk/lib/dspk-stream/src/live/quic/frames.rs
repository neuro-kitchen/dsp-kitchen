//! A tap's frames as kitchen-stream's [`Frame`]s, for the deadline and datagram deliveries
//! (kitchen-stream moves them; the live protocol keeps its own `TapFrame`). Every field maps one
//! to one; the tap's number is the frame's stream.

use kitchen_stream::Frame;

use super::super::wire;

/// The first tap number; numbers run 1..=[`LAST_TAP`] and then start again (a connection would
/// need 65 535 subscriptions open at once to reuse one still in use).
pub const LAST_TAP: u32 = u16::MAX as u32;

/// The tap number for the `n`-th subscription of a connection (from 1).
pub fn tap_number(n: u32) -> u32 {
    (n.saturating_sub(1) % LAST_TAP) + 1
}

pub fn to_frame(f: wire::TapFrame) -> Frame {
    Frame {
        stream: f.tap as u16,
        sequence: f.sequence,
        first_sample: f.first_sample,
        count: f.count,
        source_time_ns: f.source_time_ns,
        sent_unix_ns: f.sent_unix_ns,
        lost_before: f.lost_before,
        keyframe: f.keyframe,
        data: f.data,
    }
}

pub fn from_frame(f: Frame) -> wire::TapFrame {
    wire::TapFrame {
        tap: u32::from(f.stream),
        sequence: f.sequence,
        first_sample: f.first_sample,
        count: f.count,
        source_time_ns: f.source_time_ns,
        sent_unix_ns: f.sent_unix_ns,
        lost_before: f.lost_before,
        data: f.data,
        keyframe: f.keyframe,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_field_goes_both_ways() {
        let tap = wire::TapFrame {
            tap: LAST_TAP,
            sequence: u64::MAX,
            first_sample: u64::MAX - 1,
            count: u32::MAX,
            source_time_ns: u64::MAX - 2,
            sent_unix_ns: 1,
            lost_before: u64::MAX - 3,
            data: (0..=255).collect(),
            keyframe: true,
        };
        assert_eq!(from_frame(to_frame(tap.clone())), tap);
    }

    #[test]
    fn tap_numbers_fit_a_stream_number() {
        assert_eq!(tap_number(1), 1);
        assert_eq!(tap_number(LAST_TAP), LAST_TAP);
        assert_eq!(tap_number(LAST_TAP + 1), 1, "then from 1 again, never 0");
        assert!((1..200_000).map(tap_number).all(|t| (1..=LAST_TAP).contains(&t)));
    }
}
