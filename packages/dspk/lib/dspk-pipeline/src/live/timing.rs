//! How long each part of a live chain takes per block, measured as it runs: the last blocks'
//! times per segment (fused steps run as one, named by their last step), for the device's health.

use std::collections::VecDeque;
use std::time::Duration;

/// Blocks kept per part.
const KEPT: usize = 200;

/// The last blocks' times of each part.
#[derive(Debug, Default, Clone)]
pub struct StepTimes {
    parts: Vec<(String, VecDeque<u32>)>,
}

impl StepTimes {
    /// Parts named `nodes`, in order.
    pub fn new(nodes: impl IntoIterator<Item = String>) -> Self {
        Self { parts: nodes.into_iter().map(|n| (n, VecDeque::with_capacity(KEPT))).collect() }
    }

    /// Part `i` took `took` for one block.
    pub fn record(&mut self, i: usize, took: Duration) {
        if let Some((_, times)) = self.parts.get_mut(i) {
            if times.len() == KEPT {
                times.pop_front();
            }
            times.push_back(took.as_micros().min(u32::MAX as u128) as u32);
        }
    }

    /// Each part's median and longest time (µs) over the blocks kept.
    pub fn summary(&self) -> Vec<(String, u32, u32)> {
        self.parts
            .iter()
            .filter(|(_, t)| !t.is_empty())
            .map(|(node, times)| {
                let mut sorted: Vec<u32> = times.iter().copied().collect();
                sorted.sort_unstable();
                (node.clone(), sorted[sorted.len() / 2], *sorted.last().expect("not empty"))
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_median_and_the_longest_of_the_last_blocks() {
        let mut t = StepTimes::new(["iir".to_string(), "crossings".to_string()]);
        for us in [10, 30, 20] {
            t.record(0, Duration::from_micros(us));
        }
        t.record(7, Duration::from_micros(5));
        assert_eq!(t.summary(), [("iir".to_string(), 20, 30)], "a part without blocks is left out");
        for _ in 0..KEPT {
            t.record(0, Duration::from_micros(1));
        }
        assert_eq!(t.summary()[0].2, 1, "only the last blocks count");
    }
}
