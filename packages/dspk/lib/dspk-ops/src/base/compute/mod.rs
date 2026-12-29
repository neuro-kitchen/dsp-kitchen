//! The compute layer (`compute` feature): kitchen-compute, the single entry point through which
//! every neuro-kitchen crate reaches a CubeCL backend, with dspk's own kernel helpers.
//!
//! From kitchen-compute:
//! - [`ComputeTask`] / [`ComputeTarget::run`](crate::base::device::ComputeTarget): run generic work on
//!   the selected backend; device lifetime ([`open_device`], [`shutdown_devices`], [`exit_now`]).
//! - [`tune`], [`pinning`], [`mod@bench`]: autotuning, pinned choices, device-synchronised timing.
//! - [`budget`]: the one device-memory budget of the process ([`budget::DeviceBudget`]).
//!
//! dspk's own:
//! - [`LaunchGeometry`]: cube sizes and counts, named for channels and samples.
//! - [`pointwise`]: the per-sample op codes.
//! - `vector_widths`, `vector_width`: the SIMD widths a device offers.
//! - [`limits`]: buffer sizes checked as [`crate::base::DspError`]s.
//!
//! Algorithm crates (`dspk-ops`, `dspk-synapse`, …) take a `Client` and use these; they never
//! inspect or special-case the device.

use cubecl::prelude::Client;

use crate::core::DspFloat;

pub use kitchen_math::compute::{launch, limits, pointwise};

pub use kitchen_compute::{bench, budget, pinning, tune};

pub use crate::base::device::{ComputeError, ComputeTarget, RUNTIME_ENV, TEST_RUNTIMES_ENV};
pub use kitchen_compute::configure_backend as configure_runtime;
#[cfg(all(target_family = "wasm", feature = "wgpu"))]
pub use kitchen_compute::open_browser_gpu;
pub use kitchen_compute::{
    ComputeTask, browser_gpu_lost, exit_now, open_device, release_device_memory, shutdown_devices,
};
pub use kitchen_compute::{NEGATIVE_INFINITY_BITS, POSITIVE_INFINITY_BITS, negative_infinity, positive_infinity};
pub use kitchen_compute::{PinnedChoices, pin_tuned_choices, tuned_choices_pinned};
pub use launch::{
    LaunchGeometry, RowShare, channel_position, element_position, row_position, row_share, sample_position,
};
pub use limits::MAX_DEVICE_ELEMENTS;

/// The element count of a device buffer of shape `dims`, or an error naming `what` if it overflows
/// or passes [`MAX_DEVICE_ELEMENTS`] (kitchen-math's check, with dspk's error type).
pub fn device_elements(what: &str, dims: &[usize]) -> crate::base::DspResult<usize> {
    Ok(limits::device_elements(what, dims)?)
}

/// The vector widths above 1 that `client` offers for `F`.
pub(crate) fn vector_widths<F: DspFloat>(client: &Client) -> Vec<usize> {
    client.io_optimized_vector_sizes(size_of::<F>()).filter(|&w| w > 1).collect()
}

/// The widest vector width up to `at_most` (above 1) that `client` offers for `F`.
pub(crate) fn vector_width<F: DspFloat>(client: &Client, at_most: usize) -> Option<usize> {
    client.io_optimized_vector_sizes(size_of::<F>()).filter(|&w| w > 1 && w <= at_most).max()
}

pub use pointwise::{
    POINTWISE_ABS, POINTWISE_AFFINE, POINTWISE_CLAMP, POINTWISE_LOG10, POINTWISE_SQRT, POINTWISE_SQUARE,
    apply_pointwise,
};

/// Environment variable: `0` turns off the compiled-kernel cache (autotune decisions still persist).
pub const KERNEL_CACHE_ENV: &str = "DSPK_KERNEL_CACHE";

/// Environment variable: directory for CubeCL's caches (autotune decisions, compiled kernels);
/// default: the user cache directory.
pub const CACHE_DIR_ENV: &str = "DSPK_CACHE_DIR";
