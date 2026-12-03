//! Sample-rate conversion on the device, following `scipy.signal`:
//!
//! - [`execute_resample_poly`]: rational `up / down` resampling with a polyphase FIR (`resample_poly`).
//! - [`mod@decimate`]: integer down-sampling behind an anti-aliasing filter (`decimate`).
//! - [`design`]: the windowed-sinc FIR design both use (`firwin`).
//! - [`fractional`]: fractional-delay (sub-sample shift) interpolation with a windowed sinc, host
//!   and device.

pub mod decimate;
pub mod design;
pub mod fractional;
pub mod kernels;
pub mod poly;

pub use decimate::{DECIMATE_DEFAULT, DecimateFilter, decimate_len, execute_decimate};
pub use design::{FirWindow, firwin};
pub use fractional::{fractional_delay, fractional_delay_taps, fractional_delay_taps_device};
pub use poly::{
    RESAMPLE_POLY_DEFAULT_EDGE, ResampleFilter, ResampleKernel, execute_resample_poly, execute_resample_poly_with,
    resample_poly_len,
};
