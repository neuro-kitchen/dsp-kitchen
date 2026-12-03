//! Kernels of the snippet extractors: the sinc-realigned one ([`super::execute_extract_sinc_in_vram`]:
//! one unit per event finds its trough shift, one unit per output sample applies the taps) and the
//! masked gather ([`super::execute_gather_masked`]).

mod extract;
mod gather_masked;

pub use extract::*;
pub use gather_masked::*;
