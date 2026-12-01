//! Template matching (peelers): SpyKING CIRCUS 2's circus-omp and Tridesclous 2's tdc peeler.

/// circus-omp: dspk-ops' ([`dspk_ops::linalg::omp`]).
pub use dspk_ops::linalg::omp;
pub mod tdc_peeler;

pub use omp::{CircusOmp, OmpOptions, OmpSpike};
pub use tdc_peeler::{FineFilter, TdcPeeler, TdcPeelerOptions, TdcSpike, fine_prototype};
