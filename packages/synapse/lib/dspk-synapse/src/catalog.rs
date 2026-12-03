//! synapse's entries for dspk-hub (feature `hub`): the files dspk's sorters and models read but do
//! not ship (`catalog.json` next to this file is the catalog).

use dspk_hub::Catalog;

/// The catalog document, compiled in.
pub const SYNAPSE_CATALOG_JSON: &str = include_str!("catalog.json");

/// Kilosort4's predefined temporal basis and universal templates (`wTEMP.npz`: `wPCA`, `wTEMP`,
/// 6 × 61 float32 each), used when templates are not learned from the recording.
pub const KILOSORT4_WTEMP: &str = "kilosort4/wtemp-v1";

/// The catalog: synapse's entries merged with the user's file ([`dspk_hub::catalog::CATALOG_ENV`]).
///
/// # Errors
///
/// When a document is not a catalog.
pub fn load() -> anyhow::Result<Catalog> {
    Catalog::load_with(&[SYNAPSE_CATALOG_JSON])
}

/// Downloads (unless cached) and verifies entry `id` of [`load`], returning its local path.
///
/// # Errors
///
/// When the id is unknown, the download fails or the file does not match.
pub fn pull(id: &str) -> anyhow::Result<std::path::PathBuf> {
    dspk_hub::pull(&load()?, id)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_entry_is_verifiable_and_credited() {
        let catalog = Catalog::from_json_str(SYNAPSE_CATALOG_JSON).unwrap();
        assert!(!catalog.entries().is_empty());
        for e in catalog.entries() {
            assert_eq!(e.sha256.len(), 64, "{}: SHA-256 required", e.id);
            assert!(e.size_bytes > 0, "{}: size required", e.id);
            assert!(e.credit.paper.as_ref().is_some_and(|p| !p.doi.is_empty()), "{}: paper DOI required", e.id);
        }
        let ks = catalog.get(KILOSORT4_WTEMP).unwrap();
        assert_eq!(ks.file_name, "wTEMP.npz");
        assert!(
            ks.credit.citation().starts_with("Pachitariu … Stringer (2024). Spike sorting with Kilosort4."),
            "{}",
            ks.credit.citation()
        );
    }
}
