//! Template matching: matching pursuit on [`crate::WaveformTemplate`]s ([`matching_pursuit`], a
//! [`crate::SpikeMatcher`]), SpyKING CIRCUS 2's circus-omp (dspk-ops' [`omp`]) and Tridesclous 2's
//! tdc peeler ([`tdc_peeler`], ported from SpikeInterface, MIT, see `NOTICE.md`).

pub mod matching_pursuit;
pub mod tdc_peeler;

/// Circus-omp: dspk-ops' ([`dspk_ops::linalg::omp`]).
pub use dspk_ops::linalg::omp;

pub use matching_pursuit::{MatchingPursuitMatcher, match_spikes_matching_pursuit};
pub use omp::{CircusOmp, OmpOptions, OmpSpike};
pub use tdc_peeler::{FineFilter, TdcPeeler, TdcPeelerOptions, TdcSpike, fine_prototype};
