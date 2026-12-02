//! Clustering of point sets on the device (from dspk-synapse, plan 52): k-means and e-means,
//! Gaussian mixtures, HDBSCAN, density peaks, bipartite (kNN-graph) clustering, KDE merging,
//! subsampling. Points are feature-major (`[d, n]`, [`points`]).

pub mod assign;
pub mod bipartite;
pub mod density_peaks;
pub mod emeans;
pub mod gmm;
pub mod hdbscan;
pub mod kde_merge;
/// Device kernels; public for the crates that launch them.
#[doc(hidden)]
pub mod kernels;
pub mod kmeans;
pub mod points;
pub mod subsample;

pub use assign::Assign;
pub use bipartite::{BipartiteClustering, BipartiteOptions, execute_bipartite_clustering, execute_nearest_neighbours};
pub use density_peaks::{DensityPeaksOptions, DensityPeaksResult, cluster_density_peaks};
pub use emeans::{
    BatchLaw, EMeansInit, EMeansOptions, EMeansRecipe, EMeansResult, cluster_emeans, emeans_recipe, execute_emeans,
    execute_emeans_with_progress,
};
pub use gmm::{GmmClusterer, GmmCovarianceKind, GmmEStep, GmmResult, cluster_gmm_bic};
pub use hdbscan::{
    DEFAULT_MIN_CLUSTER_SIZE, HdbscanOptions, cluster_hdbscan, cluster_hdbscan_progress_total, execute_hdbscan,
    execute_hdbscan_with_progress,
};
pub use kde_merge::{
    DEFAULT_DIP_THRESHOLD, DEFAULT_KDE_MIN_CLUSTER_SIZE, KdeMergeOptions, KdeMergeResult, cluster_kde_merge,
};
pub use kmeans::{
    KMeansOptions, KMeansResult, cluster_kmeans, execute_assign_with, execute_cluster_sums, execute_kmeans,
    execute_kmeans_with_progress,
};
pub use points::DevicePoints;
pub use subsample::{SubsampleOptions, subsample_peaks};
