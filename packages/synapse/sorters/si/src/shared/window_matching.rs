//! Template matching window by window: the device part of a batch of windows in order, then their
//! pursuits on the host in parallel (windows are independent), the spikes in window order.

use cubecl::server::Handle;
use dspk_ops::base::{DspResult, HaloWindow};
use dspk_ops::stages::windows::DeviceWindows;
use rayon::prelude::*;

/// Matched spikes: global sample, unit, and the amplitude as a scale of the unit's template.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MatchedSpikes {
    pub samples: Vec<u64>,
    pub units: Vec<u32>,
    pub scalings: Vec<f32>,
}

impl MatchedSpikes {
    pub fn push(&mut self, (sample, unit, scaling): (u64, u32, f32)) {
        self.samples.push(sample);
        self.units.push(unit);
        self.scalings.push(scaling);
    }
}

/// Matches every window: `prepare` turns a preprocessed device window into the values `pursue`
/// finds spikes in (global samples, those the window owns); `report` counts the windows prepared.
pub fn match_windows(
    device: &mut DeviceWindows<'_>,
    windows: &[HaloWindow],
    prepare: impl Fn(&HaloWindow, &Handle) -> Vec<f32>,
    pursue: impl Fn(&HaloWindow, Vec<f32>) -> Vec<(u64, u32, f32)> + Sync,
    mut report: impl FnMut(u64),
) -> DspResult<MatchedSpikes> {
    let batch = rayon::current_num_threads().max(1);
    let mut spikes = MatchedSpikes::default();
    let mut pending: Vec<(HaloWindow, Vec<f32>)> = Vec::with_capacity(batch);
    let flush = |pending: &mut Vec<(HaloWindow, Vec<f32>)>, spikes: &mut MatchedSpikes| {
        let found: Vec<Vec<(u64, u32, f32)>> = pending.par_drain(..).map(|(w, values)| pursue(&w, values)).collect();
        found.into_iter().flatten().for_each(|s| spikes.push(s));
    };
    let mut done = 0u64;
    device.for_each_while(windows, |w, prepared| {
        pending.push((w.clone(), prepare(w, prepared)));
        if pending.len() == batch {
            flush(&mut pending, &mut spikes);
        }
        done += 1;
        report(done);
        Ok(true)
    })?;
    flush(&mut pending, &mut spikes);
    Ok(spikes)
}
