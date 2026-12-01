//! Remote link inspection of published artifacts (the downloads themselves are kitchen-downloads').

use anyhow::{Context, Result};
use std::path::Path;
use std::time::Duration;

use crate::providers::{ProviderKind, resolve_weights_uri};

/// Summary returned when inspecting a remote or local weight URL via `HEAD` (or range probe).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RemoteLinkCheck {
    pub resolved_url: String,
    pub reachable: bool,
    pub status_code: Option<u16>,
    pub content_length: Option<u64>,
    pub detail: String,
}

/// Checks whether a model's `weights_url` is reachable via HTTP `HEAD` (or local file stat).
pub fn check_remote_link(weights_url: &str) -> Result<RemoteLinkCheck> {
    let (provider, resolved_url) = resolve_weights_uri(weights_url)?;
    if provider == ProviderKind::LocalFile {
        let local_src = resolved_url
            .strip_prefix("file://")
            .unwrap_or(&resolved_url);
        let p = Path::new(local_src);
        return if let Ok(meta) = p.metadata() {
            Ok(RemoteLinkCheck {
                resolved_url,
                reachable: true,
                status_code: Some(200),
                content_length: Some(meta.len()),
                detail: "local file exists".to_string(),
            })
        } else {
            Ok(RemoteLinkCheck {
                resolved_url,
                reachable: false,
                status_code: Some(404),
                content_length: None,
                detail: "local file not found".to_string(),
            })
        };
    }

    let client = build_http_client(Duration::from_secs(10))?;
    match client.head(&resolved_url).send() {
        Ok(resp) => {
            let code = resp.status().as_u16();
            let reachable = resp.status().is_success() || resp.status().is_redirection();
            let content_length = resp
                .headers()
                .get(reqwest::header::CONTENT_LENGTH)
                .and_then(|v| v.to_str().ok())
                .and_then(|s| s.parse::<u64>().ok());
            Ok(RemoteLinkCheck {
                resolved_url,
                reachable,
                status_code: Some(code),
                content_length,
                detail: format!("HTTP {code}"),
            })
        }
        Err(err) => Ok(RemoteLinkCheck {
            resolved_url,
            reachable: false,
            status_code: err.status().map(|s| s.as_u16()),
            content_length: None,
            detail: err.to_string(),
        }),
    }
}

/// A blocking HTTP client with `timeout`, TLS through rustls (the `ring` provider).
pub fn build_http_client(timeout: Duration) -> Result<reqwest::blocking::Client> {
    // reqwest 0.13 is built with `rustls-no-provider` (its `rustls` feature would add aws-lc-rs, a C
    // build, beside the `ring` provider dspk-stream uses), so a provider must be installed before the
    // first client. `Err` only means one is already installed (by us or the host process).
    let _ = rustls::crypto::ring::default_provider().install_default();
    reqwest::blocking::Client::builder()
        .user_agent(concat!("dspk-hub/", env!("CARGO_PKG_VERSION")))
        .timeout(timeout)
        .build()
        .context("failed to build HTTP client")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// reqwest's `rustls-no-provider` panics at client construction without an installed provider.
    #[test]
    fn http_client_builds_with_ring_provider() {
        build_http_client(Duration::from_secs(1)).unwrap();
        build_http_client(Duration::from_secs(1)).unwrap();
    }
}
