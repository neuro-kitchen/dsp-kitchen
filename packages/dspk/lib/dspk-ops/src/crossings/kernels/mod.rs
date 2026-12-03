//! Level-crossing kernels for [`super`]: count the crossings of each `(block, channel)`, write them
//! compacted, the extremum of each stretch between crossings, and one column of a buffer.
//!
//! Values are compared in *signed* space, `s · x` with `s = +1` (rising: a level above the
//! baseline) or `s = −1` (falling: a level below it), so one kernel serves both directions:
//! - an **up** crossing at `t`: `s · x[t−1] < level ≤ s · x[t]`;
//! - a **down** crossing at `t`: `s · x[t−1] ≥ release > s · x[t]`.
//!
//! At `t = 0` the previous value is `prev[ch]` (the last sample of the window before, or NaN for
//! none: NaN compares false, so the first sample of a recording never crosses).

mod column;
mod crossings;
mod extrema;

pub use column::*;
pub use crossings::*;
pub use extrema::*;
