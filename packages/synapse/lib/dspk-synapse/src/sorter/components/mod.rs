//! Building blocks shared by the SpikeInterface-based sorters (SpyKING CIRCUS 2, Tridesclous 2),
//! ported from SpikeInterface's `sortingcomponents` (MIT).

pub mod clustering;
pub mod detection;
pub mod matching;
pub mod templates;

pub use clustering::{
    AutoMergeOptions, AutoMerged, SparseFeatures, SplitOptions, auto_merge, split_clusters, truncated_svd,
};
pub use detection::{
    Candidate, LocallyExclusiveDetector, MatchedFilter, MatchedFilterOptions, MatchedPeak, Peak, PeakSign,
    convolution_weights, gather_points, locally_exclusive,
};
pub use matching::{
    CircusOmp, FineFilter, OmpOptions, OmpSpike, TdcPeeler, TdcPeelerOptions, TdcSpike, fine_prototype,
};
pub use templates::{
    CleanOptions, Merged, Templates, clean_templates, merge_by_similarity, prototype, remove_small_clusters,
    template_similarity, templates_from_svd,
};
