//! Unit templates: built up from spikes as they arrive ([`accumulate`]), their similarity and merge suggestions on [`crate::WaveformTemplate`]s
//! ([`similarity`], the one curation and every sorter use), and SpyKING CIRCUS 2's dense sparse
//! templates with their cleaning and merging ([`sparse`], ported from SpikeInterface, MIT, see
//! `NOTICE.md`). Both measure similarity with dspk-ops' L1 distance.

pub mod accumulate;
pub mod similarity;
pub mod sparse;

pub use accumulate::{TemplateAccumulator, UnitTemplateAccumulator};
pub use similarity::{compute_template_similarity_matrix, suggest_template_merges, template_similarity};
pub use sparse::{
    CleanOptions, Merged, Templates, clean_templates, lagged_similarity, merge_by_similarity, remove_small_clusters,
    templates_from_svd,
};
