//! Signal processing for multi-channel recordings on the device (any GPU through wgpu, CUDA or HIP,
//! or the CPU), written as CubeCL kernels: filters, spatial operators, statistics, linear algebra,
//! peak finding, threshold crossings and resampling.
//!
//! # Where things are
//!
//! | Need | Module | Start with |
//! |---|---|---|
//! | Chain preprocessing steps | [`stages`] | [`StageChain`], [`Stage`] |
//! | Filters (IIR, FIR, median, templates) | [`filter`] | [`filter::FilterSpec`], [`filter::DeviceFilter`] |
//! | Mix channels (CAR, whitening, Laplacian) | [`spatial`] | [`SpatialWhitening`], [`SurfaceLaplacian`] |
//! | FFT, wavelets | [`transform`] | [`transform::rfft_rows`], [`transform::execute_haar_dwt`] |
//! | Noise, percentiles, element-wise math | [`math`] | [`math::estimate_noise_std`] |
//! | Matrix products, PCA, ICA | [`linalg`] | [`PcaModel`], [`linalg::matmul`](fn@linalg::matmul) |
//! | Peaks (`find_peaks`) | [`peaks`] | [`peaks::find_peak_candidates`] |
//! | Threshold crossings as events (onset, offset, peak) | [`crossings`] | [`crossings::detect_crossings_on_device`] |
//! | Resampling | [`resampler`] | [`resampler::execute_resample_poly`] |
//! | What an op's numbers are called when they change | [`versions`] | [`versions::OpVersion`] |
//! | Device buffers and shared kernels | [`core`] | [`core::buffer`] |
//!
//! Data is a `[channels, samples]` buffer, channel-major. Functions take a cubecl `Client`, from
//! [`crate::base::compute::ComputeTarget`]: `ComputeTarget::from_env()?.client()?` picks the runtime
//! named by `DSPK_BACKEND`, otherwise the first compiled in. See [`StageChain`] for a complete
//! example.

#[cfg(test)]
#[macro_use]
mod test_support;

pub mod autotune;
pub mod base;
pub mod cluster;
pub mod core;
pub mod crossings;
pub mod error;
pub mod events;
pub mod filter;
pub mod linalg;
pub mod math;
pub mod peaks;
pub mod resampler;
pub mod spatial;
pub mod stages;
pub mod transform;
pub mod versions;

pub use error::{OpsError, OpsResult};
pub use linalg::{FastIcaModel, IcaContrast, PcaModel, PpcaModel};
pub use spatial::{SpatialWhitening, SurfaceLaplacian};
pub use stages::{Stage, StageChain};
