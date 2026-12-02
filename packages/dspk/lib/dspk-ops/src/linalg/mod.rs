//! Linear algebra on the device: matrix products ([`matmul`](fn@matmul)), covariance, symmetric
//! eigendecomposition, Cholesky; and the models built on them: [`PcaModel`], [`TopComponents`]
//! (the leading principal components of many rows, streamed in batches), [`PpcaModel`]
//! (probabilistic PCA), [`FastIcaModel`] (independent components), and [`DeviceProjection`]
//! (applying a fitted projection to device buffers).

pub mod kernels;
pub mod local_svd;
pub mod matching_pursuit;
pub mod omp;

// Moved to kitchen-math; kept at their old paths
// (a path that names both a module and a function, such as `cholesky`, brings both)
pub use kitchen_math::linalg::components::{ica, pca, ppca, projection, top as subspace};
pub use kitchen_math::linalg::factor::{cholesky, eigen, svd as truncated_svd, tridiagonal};
pub use kitchen_math::linalg::product::{covariance, matmul};
pub use kitchen_math::linalg::similarity;

pub use cholesky::{cholesky_solve, spd_inverse_logdet};
pub use covariance::{SecondMomentAccumulator, covariance_of_host};
pub use eigen::{EigenOptions, SymmetricEigen, symmetric_eigen, symmetric_eigen_batched, symmetric_eigen_host};
pub use ica::{FastIcaModel, IcaContrast};
pub use local_svd::{ChannelNeighbourhoods, LocalProject, LocalSvd, LocalSvdOptions, NO_CHANNEL};
pub use matching_pursuit::{Atom, Match, MatchingPursuitOptions, MpScore, matching_pursuit, matching_pursuit_with};
pub use matmul::MatrixView;
pub use omp::{CircusOmp, OmpOptions, OmpSpike};
pub use pca::PcaModel;
pub use ppca::PpcaModel;
pub use projection::DeviceProjection;
pub use similarity::{l1_distance, l1_similarity, pairs_above, similarity_matrix};
pub use subspace::{DeviceRows, HostRows, IndexedRows, RowSource, TopComponents, TopComponentsOptions};
pub use tridiagonal::symmetric_eigen_cpu;
pub use truncated_svd::truncated_svd;
