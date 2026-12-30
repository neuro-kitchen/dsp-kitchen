//! One case's kept values: which ops gave them, a few samples of every channel and each channel's
//! summary; how they are written (one line per channel) and compared.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// The command that writes the values of new cases (it never changes the ones there are).
pub const REWRITE: &str = "DSPK_WRITE_REFERENCES=1 cargo test -p dspk-pipeline --test references";

/// Over a whole channel: a change between the sampled values shows here.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Summary {
    mean: f64,
    rms: f64,
    min: f32,
    max: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Reference {
    /// The nodes that ran, the read and the write included.
    chain: Vec<Value>,
    /// Each op's version when the values were written.
    pub versions: BTreeMap<String, u32>,
    sample_rate_hz: f64,
    /// Samples per channel (events: how many).
    samples: usize,
    summaries: Vec<Summary>,
    /// The samples whose values are kept.
    at: Vec<usize>,
    /// Channel by channel.
    values: Vec<Vec<f32>>,
}

/// The samples kept of `n`: both ends, the two seams between windows (at 5/12 and 5/6 of the
/// recording) and three between.
fn positions(n: usize) -> Vec<usize> {
    let mut at = vec![0, 1, n / 7, n / 3, n * 5 / 12, n * 2 / 3, n * 5 / 6, n.saturating_sub(2), n.saturating_sub(1)];
    at.push((n * 5 / 12).saturating_sub(1));
    at.retain(|&i| i < n);
    at.sort_unstable();
    at.dedup();
    at
}

fn summary(row: &[f32]) -> Summary {
    let n = row.len().max(1) as f64;
    Summary {
        mean: row.iter().map(|&v| f64::from(v)).sum::<f64>() / n,
        rms: (row.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>() / n).sqrt(),
        min: row.iter().copied().fold(f32::INFINITY, f32::min),
        max: row.iter().copied().fold(f32::NEG_INFINITY, f32::max),
    }
}

impl Reference {
    /// What is kept of `rows`, the output of `chain`.
    pub fn of(chain: Vec<Value>, versions: BTreeMap<String, u32>, sample_rate_hz: f64, rows: &[Vec<f32>]) -> Self {
        let samples = rows.first().map_or(0, Vec::len);
        assert!(samples > 0, "no output of {chain:?}");
        assert!(rows.iter().flatten().all(|v| v.is_finite()), "a value that is not finite from {chain:?}");
        let at = positions(samples);
        Self {
            chain,
            versions,
            sample_rate_hz,
            samples,
            summaries: rows.iter().map(|r| summary(r)).collect(),
            values: rows.iter().map(|r| at.iter().map(|&i| r[i]).collect()).collect(),
            at,
        }
    }

    /// Says these values are of the nodes `other` ran.
    pub fn set_chain_of(&mut self, other: &Self) {
        self.chain = other.chain.clone();
    }

    /// How these values differ from `want`, a line per channel at most: values further apart than
    /// `tolerance` times the channel's peak.
    pub fn differences(&self, want: &Self, tolerance: f64) -> Vec<String> {
        // Read back as the kept one was: a decimal may move by its last bit when it is written again
        let chain: Vec<Value> = self.chain.iter().map(|n| n.to_string().parse().expect("a JSON node")).collect();
        if chain != want.chain {
            return vec!["the case's nodes are not those the values were written for".into()];
        }
        let shape = |r: &Self| (r.values.len(), r.samples, r.sample_rate_hz);
        if shape(self) != shape(want) || self.at != want.at {
            return vec![format!("(channels, samples, rate) are {:?}, were {:?}", shape(self), shape(want))];
        }
        let mut out: Vec<String> = Vec::new();
        for (op, version) in &self.versions {
            let written = want.versions.get(op);
            if written != Some(version) {
                out.push(format!("the case computes version {version} of {op}, its values are of {written:?}"));
            }
        }
        for (c, (a, b)) in self.summaries.iter().zip(&want.summaries).enumerate() {
            let peak = f64::from(b.min.abs().max(b.max.abs()));
            let mut pairs = vec![
                ("mean".to_string(), a.mean, b.mean),
                ("rms".to_string(), a.rms, b.rms),
                ("min".to_string(), f64::from(a.min), f64::from(b.min)),
                ("max".to_string(), f64::from(a.max), f64::from(b.max)),
            ];
            for (i, (x, y)) in self.at.iter().zip(self.values[c].iter().zip(&want.values[c])) {
                pairs.push((format!("sample {i}"), f64::from(*x), f64::from(*y)));
            }
            let apart = pairs.iter().filter(|(_, x, y)| (x - y).abs() > tolerance * peak).count();
            let worst = pairs.iter().max_by(|p, q| (p.1 - p.2).abs().total_cmp(&(q.1 - q.2).abs()));
            if let (true, Some((what, x, y))) = (apart > 0, worst) {
                out.push(format!(
                    "channel {c}: {apart} of {} values differ; the worst, {what}: {x} was {y} ({:.1e} of the peak, \
                     allowed {tolerance:.1e})",
                    pairs.len(),
                    (x - y).abs() / peak.max(f64::MIN_POSITIVE)
                ));
            }
        }
        out
    }
}

/// `cases` as JSON, one line per node and per channel, so a change reads as a diff.
pub fn to_text(cases: &BTreeMap<String, Reference>) -> String {
    fn json(value: &impl Serialize) -> String {
        serde_json::to_string(value).expect("plain values")
    }
    fn lines<T: Serialize>(items: &[T]) -> String {
        let items: Vec<String> = items.iter().map(|i| format!("      {}", json(i))).collect();
        format!("[\n{}\n    ]", items.join(",\n"))
    }
    let cases: Vec<String> = cases
        .iter()
        .map(|(name, r)| {
            let fields = [
                ("chain", lines(&r.chain)),
                ("versions", json(&r.versions)),
                ("sample_rate_hz", json(&r.sample_rate_hz)),
                ("samples", json(&r.samples)),
                ("summaries", lines(&r.summaries)),
                ("at", json(&r.at)),
                ("values", lines(&r.values)),
            ];
            let fields: Vec<String> = fields.iter().map(|(key, text)| format!("    {}: {text}", json(key))).collect();
            format!("  {}: {{\n{}\n  }}", json(name), fields.join(",\n"))
        })
        .collect();
    format!("{{\n{}\n}}\n", cases.join(",\n"))
}
