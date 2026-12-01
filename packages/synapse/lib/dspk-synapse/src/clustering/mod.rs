//! Clustering spikes into units: dspk-ops' clusterers (k-means, e-means, GMM, HDBSCAN, density
//! peaks, KDE merge, bipartite modularity; re-exported), and the cluster steps that need a probe or
//! templates, ported from SpikeInterface (MIT, see `NOTICE.md`): the iterative split on local
//! features ([`split`]) and the final auto-merge ([`automerge`]).

pub use dspk_ops::cluster::bipartite;
pub use dspk_ops::cluster::density_peaks;
pub use dspk_ops::cluster::emeans;
pub use dspk_ops::cluster::gmm;
pub use dspk_ops::cluster::hdbscan;
pub use dspk_ops::cluster::kde_merge;
/// Device kernels; public only for the sorter crates that launch them (`relabel_kernel`).
#[doc(hidden)]
pub mod kernels;
pub use dspk_ops::cluster::kmeans;
pub use dspk_ops::cluster::points;
pub use dspk_ops::cluster::subsample;

pub mod automerge;
pub mod split;

pub use automerge::{AutoMergeOptions, AutoMerged, auto_merge};
pub use bipartite::{BipartiteClustering, BipartiteOptions, execute_bipartite_clustering, execute_nearest_neighbours};
pub use density_peaks::{DensityPeaksOptions, DensityPeaksResult, cluster_density_peaks};
pub use emeans::{
    BatchLaw, EMeansInit, EMeansOptions, EMeansRecipe, EMeansResult, cluster_emeans, emeans_recipe, execute_emeans,
    execute_emeans_with_progress,
};
pub use gmm::{GmmClusterer, GmmCovarianceKind, GmmResult, cluster_gmm_bic};
pub use hdbscan::{
    DEFAULT_MIN_CLUSTER_SIZE, HdbscanOptions, cluster_hdbscan, cluster_hdbscan_progress_total, execute_hdbscan,
    execute_hdbscan_with_progress,
};
pub use kde_merge::{
    DEFAULT_DIP_THRESHOLD, DEFAULT_KDE_MIN_CLUSTER_SIZE, KdeMergeOptions, KdeMergeResult, cluster_kde_merge,
};
pub use kmeans::{
    KMeansOptions, KMeansResult, cluster_kmeans, execute_cluster_sums, execute_kmeans, execute_kmeans_with_progress,
};
pub use points::DevicePoints;
pub use split::{SparseFeatures, SplitOptions, split_clusters};
pub use subsample::{SubsampleOptions, subsample_peaks};
