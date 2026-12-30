//! Versions of an op's numbers. Each op has one list beside its code (`VERSIONS`), oldest first; a
//! project keeps, per step, the version it was made with, and goes on computing with it.
//!
//! What counts: the same input and parameters give numbers further apart than the tolerance the op's
//! reference tests use (`dspk-pipeline/tests/references`). A faster kernel with the same numbers is
//! not a new version.
//!
//! To change an op's numbers:
//! 1. Keep the old code: a small module beside the new one (`median/v1.rs`), or its parameters. Old
//!    and new are chosen in one place, where the pipeline makes the op's stage (`Node::stage`).
//! 2. Add an [`OpVersion`] to the op's `VERSIONS`: what changed and why, in one sentence a user reads.
//! 3. Give the op's node a pin (`dspk-pipeline/src/versions.rs` says how) and the new version its own
//!    reference cases. The old cases stay: they hold the old version to its numbers.

/// One version of an op's numbers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OpVersion {
    /// From 1, one more for each change of numbers.
    pub version: u32,
    /// What changed from the version before and why, in one sentence; empty for the first.
    pub changed: &'static str,
}

/// An op whose numbers have not changed since the first version.
pub const FIRST: &[OpVersion] = &[OpVersion { version: 1, changed: "" }];

/// The newest of `versions`.
pub fn newest(versions: &[OpVersion]) -> u32 {
    versions.last().map_or(1, |v| v.version)
}
