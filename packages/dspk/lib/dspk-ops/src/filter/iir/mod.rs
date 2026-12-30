pub mod kernels;
pub mod sos;
mod transition;

pub use sos::{DeviceFilter, PassLayout, execute_filter};

use crate::versions::{FIRST, OpVersion};

/// Versions of the `iir` op's numbers ([`crate::versions`]): its designs, and the filter that runs
/// them. A change to the filter itself is one for `sos` and `notch` too.
pub const IIR_VERSIONS: &[OpVersion] = FIRST;
/// Versions of the `sos` op's numbers: the filter alone, on sections the user gives.
pub const SOS_VERSIONS: &[OpVersion] = FIRST;
