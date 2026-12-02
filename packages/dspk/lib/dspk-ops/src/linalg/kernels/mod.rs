pub mod local_svd;
pub mod matching_pursuit;
pub mod omp;

// Moved to kitchen-math; kept at their old paths
pub use crate::core::kernels::gather_rows_kernel;
pub use kitchen_math::linalg::components::kernels::{center, subspace};
pub use kitchen_math::linalg::factor::kernels::eigen;
pub use kitchen_math::linalg::product::kernels::{covariance, matmul, view};
pub use center::center_rows_kernel;
pub use covariance::{split_rows_kernel, sum_slices_kernel};
pub use matmul::direct_matmul_kernel;
pub use subspace::{add_assign_kernel, centre_columns_kernel};
pub use view::gather_view_kernel;
