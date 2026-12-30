//! Operators that mix channels: each output channel is a weighted sum of input channels.
//!
//! - [`car`], [`common_median`]: common average and common median reference (subtract the mean or
//!   the median over channels at every sample).
//! - [`SpatialWhitening`]: ZCA whitening, global or over each channel's nearest contacts.
//! - [`SurfaceLaplacian`]: each channel minus the (distance-weighted) mean of its neighbours (HD-EMG,
//!   ECoG grids).
//! - [`sparse`]: the `[channels, channels]` matrix behind whitening and the Laplacian, applied dense
//!   or as sparse rows (CAR has its own single-pass kernel).

pub mod car;
pub mod common_median;
pub mod kernels;
pub mod kriging;
pub mod laplacian;
pub use kitchen_math::linalg::components::whitening;
pub use kitchen_math::linalg::product::sparse;

pub use car::{
    CarKernel, CmrKernel, common_median_bitonic_kernel, common_median_kernel, direct_car_kernel, execute_common_median,
    execute_common_median_with, execute_direct_car, execute_direct_car_with,
};
pub use laplacian::SurfaceLaplacian;
pub use sparse::{
    DeviceSpatialMatrix, SPARSE_MAX_ROW_FILL, SparseRows, execute_sparse_rows_multiply, execute_sparse_rows_project,
    execute_spatial_matrix_multiply,
};
pub use whitening::{DEFAULT_WHITENING_EPSILON, MIN_WHITENING_EPSILON, SpatialWhitening};

/// Versions of the `whiten` op's numbers ([`crate::versions`]): how it is fitted and applied.
pub const WHITEN_VERSIONS: &[crate::versions::OpVersion] = crate::versions::FIRST;
