//! Element-wise operations and statistics.
//!
//! On the device: scaling, clamping and per-sample functions ([`elementwise`]: rectify, square,
//! square root, log), unpacking stored integer samples to floats, per-channel
//! mean, standard deviation and noise. On the host: noise estimators ([`estimate_noise_std`],
//! median absolute deviation), percentiles and histograms ([`histogram`](mod@histogram)), running moments
//! ([`moments`]), the binomial tail ([`binomial`]), lagged cross-correlation ([`xcorr`]), windows and `sinc` ([`windows`]).

pub mod kernels;
// Moved to kitchen-math; kept at their old paths
pub use kitchen_math::core::{clamp, elementwise, scaling};
pub use kitchen_math::stats::{binomial, histogram, moments, noise as stats};
pub mod pointwise_run;
pub mod unpack;
pub mod windows;
pub mod xcorr;

pub use binomial::{binom_sf, binom_sf_interp};
pub use clamp::execute_clamp;
pub use elementwise::{Elementwise, LOG10_FLOOR, execute_elementwise};
pub use histogram::{bin_centers, percentile};
pub use moments::RunningMoments;
pub use pointwise_run::{PointwiseRun, pointwise_op};
pub use scaling::execute_scaling;
pub use stats::{
    estimate_noise_rms, estimate_noise_std, estimate_noise_trimmed, execute_channel_mad, execute_channel_mean_std,
    execute_channel_noise_std, interquartile_range, peak_to_peak, standard_error,
};
pub use unpack::{
    execute_unpack_frames, execute_unpack_stored, stored_word_bytes, stored_words, upload_stored, write_stored,
    write_stored_owned,
};
pub use windows::{bessel_i0, blackman_window, gaussian_window, hamming_window, hann_window, kaiser_window, sinc};
pub use xcorr::{LagPeak, cross_correlation, lagged_dot, parabolic_vertex_offset, peak_lag};

use crate::versions::{FIRST, OpVersion};

/// Versions of the `scale` op's numbers ([`crate::versions`]).
pub const SCALE_VERSIONS: &[OpVersion] = FIRST;
/// Versions of the `subtract_baseline` op's numbers ([`crate::versions`]).
pub const SUBTRACT_BASELINE_VERSIONS: &[OpVersion] = FIRST;
/// Versions of the `clamp` op's numbers ([`crate::versions`]).
pub const CLAMP_VERSIONS: &[OpVersion] = FIRST;
/// Versions of the `rectify` op's numbers ([`crate::versions`]).
pub const RECTIFY_VERSIONS: &[OpVersion] = FIRST;
/// Versions of the `square` op's numbers ([`crate::versions`]).
pub const SQUARE_VERSIONS: &[OpVersion] = FIRST;
/// Versions of the `sqrt` op's numbers ([`crate::versions`]).
pub const SQRT_VERSIONS: &[OpVersion] = FIRST;
/// Versions of the `log10` op's numbers ([`crate::versions`]).
pub const LOG10_VERSIONS: &[OpVersion] = FIRST;
