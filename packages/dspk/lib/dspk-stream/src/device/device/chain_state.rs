//! What the chain's thread keeps about the chain's taps ([`ChainState`]).

use super::*;
use crate::device::events_file::EventsWriter;

/// What the chain's thread keeps about the chain's taps.
#[derive(Default)]
pub(super) struct ChainState {
    pub(super) names: Vec<String>,
    pub(super) taps: Vec<wire::TapInfo>,
    pub(super) layouts: Vec<LiveLayout>,
    pub(super) rings: HashMap<usize, Arc<LiveRing>>,
    pub(super) derived: HashMap<usize, LiveZarrWriter>,
    pub(super) events: HashMap<usize, EventsWriter>,
    pub(super) events_written: u64,
    /// Events each step emitted over the last seconds (arrival, count), and their rate per second.
    events_seen: HashMap<String, VecDeque<(Instant, usize)>>,
    events_rate: HashMap<String, f64>,
}

impl ChainState {
    /// Each step's time per block, from the runner's own measures, and the events its taps emit.
    pub(super) fn node_timings(&self, runner: &LiveRunner) -> Vec<wire::NodeTiming> {
        runner
            .step_timings()
            .into_iter()
            .map(|(node, median_us, max_us)| wire::NodeTiming {
                events_per_s: self.events_rate.get(&node).copied().unwrap_or(0.0),
                node,
                median_us,
                max_us,
            })
            .collect()
    }

    /// `node` emitted `n` events now.
    pub(super) fn count_events(&mut self, node: &str, n: usize) {
        let now = Instant::now();
        let seen = self.events_seen.entry(node.to_string()).or_default();
        seen.push_back((now, n));
        while seen.front().is_some_and(|(t, _)| now.duration_since(*t) > RATE_WINDOW) {
            seen.pop_front();
        }
        let span = seen.front().map_or(0.0, |(t, _)| now.duration_since(*t).as_secs_f64()).max(1.0);
        let total: usize = seen.iter().map(|(_, n)| n).sum();
        self.events_rate.insert(node.to_string(), total as f64 / span);
    }

    /// For `chain` (a new one: rings, names and layouts made again; recorded stores stay open).
    pub(super) fn reset(&mut self, device: &LiveDevice, chain: &LiveChain, shared: &RunShared) {
        let src = &device.sources[device.chain_source(chain)].layout;
        self.names = chain.taps.iter().map(|t| t.name.clone()).collect();
        self.taps = device.chain_taps(chain);
        let unit = src.channels.first().map(|c| c.unit.clone()).unwrap_or_default();
        self.layouts = self
            .taps
            .iter()
            .map(|t| LiveLayout {
                name: t.name.clone(),
                channels: t
                    .channels
                    .iter()
                    .map(|c| dspk_ops::base::ChannelInfo {
                        name: c.name.clone(),
                        gain: 1.0,
                        offset: 0.0,
                        unit: unit.clone(),
                    })
                    .collect(),
                sample_rate: src.sample_rate,
                format: SampleFormat::F32,
            })
            .collect();
        self.rings = chain
            .taps
            .iter()
            .enumerate()
            .filter(|(_, t)| t.kind == LiveTapKind::Samples)
            .map(|(i, _)| {
                let capacity =
                    LiveRing::capacity_for(&self.layouts[i], DERIVED_RING_SECONDS, device.config.ring.max_mb << 20, 1);
                (i, Arc::new(LiveRing::new(self.layouts[i].clone(), capacity)))
            })
            .collect();
        let mut derived = lock(&shared.derived);
        derived.clear();
        for (i, ring) in &self.rings {
            derived.insert(self.names[*i].clone(), ring.clone());
        }
    }
}
