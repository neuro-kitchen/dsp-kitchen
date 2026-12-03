//! Flat peaks as the host takes them: device candidates are the first sample of a flat run; the host
//! takes its middle one (rounded down), and only when the run ends lower.

use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::core::layout::gather_points;
use crate::peaks::{PeakCandidates, Polarity};

/// Samples looked at after each flat candidate at a time.
const REACH: usize = 8;

/// `found` (of the `[channels, samples]` device buffer `trace`) as `(sample, value)` per channel, flat
/// peaks at their middle sample and those that do not end lower left out.
pub(super) fn settle_flat_peaks(
    client: &Client,
    trace: &Handle,
    channels: usize,
    samples: usize,
    found: &PeakCandidates<f32>,
    polarity: Polarity,
) -> Vec<Vec<(usize, f32)>> {
    let read = |points: &[(u32, u32)]| {
        let (rows, at): (Vec<u32>, Vec<u32>) = points.iter().copied().unzip();
        gather_points(client, trace, &rows, &at, channels * samples, samples)
    };
    // (channel, first sample, value, sample looked at next); candidates are inside the trace's ends
    let mut open: Vec<(usize, usize, f32, usize)> = Vec::new();
    for ch in 0..channels {
        let (times, values) = found.channel(ch);
        open.extend(times.iter().zip(values).map(|(&t, &v)| (ch, t as usize, v, t as usize + 1)));
    }
    let mut out: Vec<Vec<(usize, f32)>> = vec![Vec::new(); channels];
    let mut width = 1;
    while !open.is_empty() {
        let points: Vec<(u32, u32)> = open
            .iter()
            .flat_map(|&(ch, _, _, at)| (0..width).map(move |k| (ch as u32, (at + k).min(samples - 1) as u32)))
            .collect();
        let ahead = read(&points);
        let mut still = Vec::new();
        for (&(ch, t, v, at), next) in open.iter().zip(ahead.chunks_exact(width)) {
            match next.iter().position(|&x| x != v) {
                Some(k) => {
                    let sign = match polarity {
                        Polarity::Positive => 1.0,
                        Polarity::Negative => -1.0,
                        Polarity::Both => v.signum(),
                    };
                    if sign * next[k] < sign * v {
                        out[ch].push(((t + at + k - 1) / 2, v));
                    }
                }
                // A run to the end of the trace is no peak
                None if at + width >= samples => {}
                None => still.push((ch, t, v, at + width)),
            }
        }
        open = still;
        width = REACH;
    }
    out.iter_mut().for_each(|list| list.sort_unstable_by_key(|&(t, _)| t));
    out
}
