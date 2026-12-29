//! Artifact URIs (`hf://`, `gh://`, `zenodo://`, `https://`, `file://`) to the URLs they are
//! fetched from: kitchen-downloads' providers, under this crate's names and error type.

use anyhow::{Result, anyhow, ensure};
pub use kitchen_downloads::providers::Provider as ProviderKind;

/// The provider of `uri` (any supported scheme) and the URL (or `file://` path) to fetch.
pub fn resolve_weights_uri(uri: &str) -> Result<(ProviderKind, String)> {
    kitchen_downloads::providers::resolve(uri).map_err(|e| anyhow!(e))
}

fn resolve_scheme(uri: &str, scheme: &str) -> Result<String> {
    ensure!(uri.starts_with(scheme), "URI '{uri}' does not start with '{scheme}'");
    Ok(resolve_weights_uri(uri)?.1)
}

/// `hf://<org>/<repo>[@<revision>]/<path>` to its Hugging Face URL.
pub fn resolve_hf_uri(uri: &str) -> Result<String> {
    resolve_scheme(uri, "hf://")
}

/// `gh://<org>/<repo>[@<revision>]/<path>` to its `raw.githubusercontent.com` URL.
pub fn resolve_gh_uri(uri: &str) -> Result<String> {
    resolve_scheme(uri, "gh://")
}

/// `zenodo://<record_id>/<filename>` to its Zenodo URL.
pub fn resolve_zenodo_uri(uri: &str) -> Result<String> {
    resolve_scheme(uri, "zenodo://")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_provider_uri_resolvers() {
        let (kind, hf) = resolve_weights_uri("hf://SpikeInterface/UnitRefine@main/models/unitrefine.onnx").unwrap();
        assert_eq!(kind, ProviderKind::HuggingFace);
        assert_eq!(hf, "https://huggingface.co/SpikeInterface/UnitRefine/resolve/main/models/unitrefine.onnx");

        let (_, gh) = resolve_weights_uri("gh://MouseLand/Kilosort@v4.0/kilosort/models/wPCA.npy").unwrap();
        assert_eq!(gh, "https://raw.githubusercontent.com/MouseLand/Kilosort/v4.0/kilosort/models/wPCA.npy");

        let (zkind, zenodo) = resolve_weights_uri("zenodo://5163414/unet_ephys.onnx").unwrap();
        assert_eq!(zkind, ProviderKind::Zenodo);
        assert_eq!(zenodo, "https://zenodo.org/records/5163414/files/unet_ephys.onnx?download=1");

        assert!(resolve_gh_uri("hf://a/b/c").is_err(), "another provider's URI");
    }
}
