pub mod bipartite;
pub mod cbss;
pub mod density_peaks;
pub mod emeans;
pub mod gmm;
pub mod hdbscan;
pub mod kde_merge;
/// Device kernels; public only for the sorter crates that launch them (`relabel_kernel`).
#[doc(hidden)]
pub mod kernels;
pub mod kmeans;
pub mod matching_pursuit;
pub mod points;
pub mod similarity;
pub mod subsample;

pub use bipartite::{BipartiteClustering, BipartiteOptions, execute_bipartite_clustering, execute_nearest_neighbours};
pub use cbss::{ConvolutiveBssDecomposer, MotorUnitPulseTrain};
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
pub use matching_pursuit::{MatchingPursuitMatcher, match_spikes_matching_pursuit};
pub use points::DevicePoints;
pub use similarity::{compute_template_similarity_matrix, suggest_template_merges, template_max_cosine_similarity};
pub use subsample::{SubsampleOptions, subsample_peaks};
