//! Git-like content-addressed revision log for a device's live pipeline.
//!
//! Every `configure` (`deposit_program`) and live `set_parameter` (`set_scalar`) creates an
//! immutable [`PipelineRevision`] with a SHA-256 content id, parent link, actor, structured diff,
//! and the exact `effective_sample` where it took effect. Recorded sessions mirror every revision
//! into `session-live.jsonl` so offline replay can reconstruct time-varying parameters bit-for-bit.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// One immutable revision of a device's live pipeline.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PipelineRevision {
    /// Monotonic 1-based revision number within this device session.
    pub num: u64,
    /// Short content-addressed id (first 12 hex chars of SHA-256 over the canonical spec + change).
    pub rev_id: String,
    /// Previous revision's `rev_id`, if any.
    pub parent_rev: Option<String>,
    /// Sample index on the chain's source where this revision took effect (0 when idle).
    pub effective_sample: u64,
    /// Device wall-clock timestamp (Unix ns).
    pub unix_ns: u64,
    /// Client/director name that made the change.
    pub actor: String,
    /// `"deposit_program"` or `"set_scalar"`.
    pub change_type: String,
    /// Human-readable one-line summary.
    pub summary: String,
    /// Structured diff lines (`- old`, `+ new`).
    pub diff: Vec<String>,
}

/// Append-only in-memory revision history for a [`crate::device::LiveDevice`].
#[derive(Debug, Default, Clone)]
pub struct RevisionLog {
    entries: Vec<PipelineRevision>,
}

impl RevisionLog {
    /// Appends a new revision and returns a clone of it.
    pub fn commit(
        &mut self,
        spec_json: &str,
        effective_sample: u64,
        unix_ns: u64,
        actor: impl Into<String>,
        change_type: impl Into<String>,
        summary: impl Into<String>,
        diff: Vec<String>,
    ) -> PipelineRevision {
        let num = self.entries.len() as u64 + 1;
        let parent_rev = self.entries.last().map(|r| r.rev_id.clone());
        let rev_id = short_hash(spec_json, parent_rev.as_deref(), num);
        let rev = PipelineRevision {
            num,
            rev_id,
            parent_rev,
            effective_sample,
            unix_ns,
            actor: actor.into(),
            change_type: change_type.into(),
            summary: summary.into(),
            diff,
        };
        self.entries.push(rev.clone());
        rev
    }

    pub fn latest(&self) -> Option<&PipelineRevision> {
        self.entries.last()
    }

    pub fn list(&self) -> Vec<PipelineRevision> {
        self.entries.clone()
    }
}

fn short_hash(spec_json: &str, parent: Option<&str>, num: u64) -> String {
    let mut h = Sha256::new();
    h.update(num.to_le_bytes());
    if let Some(p) = parent {
        h.update(p.as_bytes());
    }
    h.update(spec_json.as_bytes());
    let d = h.finalize();
    format!("{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}", d[0], d[1], d[2], d[3], d[4], d[5])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chains_revisions_with_parent_hashes() {
        let mut log = RevisionLog::default();
        let r1 = log.commit("{\"a\":1}", 0, 100, "alice", "deposit_program", "initial", vec!["+ hp".into()]);
        let r2 = log.commit(
            "{\"a\":2}",
            30_000,
            200,
            "alice",
            "set_scalar",
            "a: 1 -> 2",
            vec!["- a=1".into(), "+ a=2".into()],
        );
        assert_eq!(r1.num, 1);
        assert_eq!(r1.parent_rev, None);
        assert_eq!(r2.num, 2);
        assert_eq!(r2.parent_rev.as_deref(), Some(r1.rev_id.as_str()));
        assert_ne!(r1.rev_id, r2.rev_id);
        assert_eq!(r1.rev_id.len(), 12);
    }
}
