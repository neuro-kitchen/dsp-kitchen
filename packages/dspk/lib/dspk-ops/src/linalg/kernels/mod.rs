pub mod center;
pub mod covariance;
pub mod eigen;
pub mod local_svd;
pub mod matching_pursuit;
pub mod matmul;
pub mod omp;
pub mod subspace;
pub mod view;

pub use crate::core::kernels::gather_rows_kernel;
pub use center::center_rows_kernel;
pub use covariance::{split_rows_kernel, sum_slices_kernel};
pub use matmul::direct_matmul_kernel;
pub use subspace::{add_assign_kernel, centre_columns_kernel};
pub use view::gather_view_kernel;
