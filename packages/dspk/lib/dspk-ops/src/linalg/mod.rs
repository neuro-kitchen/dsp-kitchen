//! Linear algebra on the device: matrix products ([`matmul`](fn@matmul)), covariance, symmetric
//! eigendecomposition, Cholesky; and the models built on them: [`PcaModel`], [`TopComponents`]
//! (the leading principal components of many rows, streamed in batches), [`PpcaModel`]
//! (probabilistic PCA), [`FastIcaModel`] (independent components), and [`DeviceProjection`]
//! (applying a fitted projection to device buffers).

pub mod cholesky;
pub mod covariance;
pub mod eigen;
pub mod ica;
pub mod kernels;
pub mod local_svd;
pub mod matching_pursuit;
pub mod matmul;
pub mod omp;
pub mod pca;
pub mod ppca;
pub mod projection;
pub mod similarity;
pub mod subspace;
pub mod tridiagonal;
pub mod truncated_svd;

pub use cholesky::{cholesky, cholesky_solve, spd_inverse_logdet};
pub use covariance::{SecondMomentAccumulator, covariance, covariance_of_host};
pub use eigen::{EigenOptions, SymmetricEigen, symmetric_eigen, symmetric_eigen_batched, symmetric_eigen_host};
pub use ica::{FastIcaModel, IcaContrast};
pub use local_svd::{ChannelNeighbourhoods, LocalProject, LocalSvd, LocalSvdOptions, NO_CHANNEL};
pub use matching_pursuit::{Atom, Match, MatchingPursuitOptions, MpScore, matching_pursuit, matching_pursuit_with};
pub use matmul::{MatrixView, matmul};
pub use omp::{CircusOmp, OmpOptions, OmpSpike};
pub use pca::PcaModel;
pub use ppca::PpcaModel;
pub use projection::DeviceProjection;
pub use similarity::{l1_distance, l1_similarity, pairs_above, similarity_matrix};
pub use subspace::{DeviceRows, HostRows, IndexedRows, RowSource, TopComponents, TopComponentsOptions};
pub use tridiagonal::symmetric_eigen_cpu;
pub use truncated_svd::truncated_svd;
