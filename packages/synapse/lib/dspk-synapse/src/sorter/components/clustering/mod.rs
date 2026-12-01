//! Cluster refinement: iterative splits on sparse features, and template-based auto-merging.

pub mod automerge;
pub mod split;

pub use automerge::{AutoMergeOptions, AutoMerged, auto_merge};
pub use split::{SparseFeatures, SplitOptions, split_clusters, truncated_svd};
