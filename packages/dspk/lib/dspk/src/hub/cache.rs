//! Local cache of downloaded artifacts (`~/.cache/dspk/hub/` or `DSPK_HUB_DIR`), kept by
//! kitchen-downloads: `models/<family>/<slug>/<file>` plus an index of each installed file's hash
//! and size, so status checks never re-read the files ([`HubCache::verify`] does). A download goes
//! to a temporary name, is hashed while it streams, and is committed only when its SHA-256 and size
//! match.

use std::path::{Path, PathBuf};

use anyhow::{Result, anyhow};
use serde::{Deserialize, Serialize};

use crate::hub::Artifact;

/// Environment variable overriding the cache root.
pub const HUB_DIR_ENV: &str = "DSPK_HUB_DIR";

/// Local state of an artifact.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ArtifactStatus {
    /// Downloaded and recorded with the expected hash and size.
    Installed,
    /// Not downloaded.
    Available,
    /// A file is present but its record or size does not match the expected artifact.
    Corrupted,
}

impl ArtifactStatus {
    /// Badge for CLI tables.
    pub fn badge(self) -> &'static str {
        match self {
            Self::Installed => "[INSTALLED]",
            Self::Available => "[AVAILABLE]",
            Self::Corrupted => "[CORRUPTED]",
        }
    }
}

impl std::fmt::Display for ArtifactStatus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.badge())
    }
}

impl From<kitchen_downloads::Status> for ArtifactStatus {
    fn from(s: kitchen_downloads::Status) -> Self {
        match s {
            kitchen_downloads::Status::Installed => Self::Installed,
            kitchen_downloads::Status::Available => Self::Available,
            kitchen_downloads::Status::Corrupted => Self::Corrupted,
        }
    }
}

impl From<&Artifact> for kitchen_downloads::Artifact {
    fn from(a: &Artifact) -> Self {
        Self {
            id: a.id.clone(),
            family: a.family.clone(),
            file_name: a.file_name.clone(),
            uri: a.url.clone(),
            sha256: a.sha256.clone(),
            bytes: a.size_bytes,
        }
    }
}

/// The local cache directory. See the module docs.
#[derive(Debug, Clone)]
pub struct HubCache {
    root_dir: PathBuf,
    hub: kitchen_downloads::Hub,
}

impl HubCache {
    /// `$DSPK_HUB_DIR`, else `<user cache>/dspk/hub`.
    pub fn from_env_or_default() -> Self {
        if let Ok(dir) = std::env::var(HUB_DIR_ENV)
            && !dir.trim().is_empty()
        {
            return Self::new(PathBuf::from(dir.trim()));
        }
        let base = dirs::cache_dir()
            .or_else(|| dirs::home_dir().map(|h| h.join(".cache")))
            .unwrap_or_else(|| PathBuf::from(".cache"));
        Self::new(base.join("dspk").join("hub"))
    }

    /// The cache at `root_dir`.
    pub fn new(root_dir: impl Into<PathBuf>) -> Self {
        let root_dir = root_dir.into();
        let hub = kitchen_downloads::Hub::new(root_dir.join("models"));
        Self { root_dir, hub }
    }

    /// The cache's folder.
    pub fn root_dir(&self) -> &Path {
        &self.root_dir
    }

    /// Local path of the artifact's file (`<root>/models/<family>/<slug>/<file>`).
    pub fn path(&self, artifact: &Artifact) -> PathBuf {
        self.hub.path(&artifact.into())
    }

    /// Status from the index and the file's size (no hashing; see [`Self::verify`]).
    pub fn status(&self, artifact: &Artifact) -> ArtifactStatus {
        self.hub.status(&artifact.into()).into()
    }

    /// Downloads and verifies `artifact` unless it is installed, returning its local path.
    pub fn pull(&self, artifact: &Artifact) -> Result<PathBuf> {
        self.hub.pull(&artifact.into(), &mut |_, _| {}, None).map_err(|e| anyhow!("{}: {e}", artifact.id))
    }

    /// Re-hashes the cached file: `Installed` only when hash and size match, with the hash found.
    pub fn verify(&self, artifact: &Artifact) -> Result<(ArtifactStatus, Option<String>)> {
        let path = self.path(artifact);
        if !path.exists() {
            return Ok((ArtifactStatus::Available, None));
        }
        let (digest, _) = compute_file_sha256(&path)?;
        Ok((self.hub.verify(&artifact.into()).into(), Some(digest)))
    }

    /// Removes an artifact's folder and index entry; `true` when it was there.
    pub fn remove(&self, artifact: &Artifact) -> Result<bool> {
        self.hub.remove(&artifact.into()).map_err(|e| anyhow!(e))
    }

    /// Removes every cached artifact and the index; returns the bytes freed.
    pub fn clean_all(&self) -> Result<u64> {
        self.hub.clean().map_err(|e| anyhow!(e))
    }
}

/// Lowercase hex SHA-256 and byte length of a file.
pub fn compute_file_sha256(path: &Path) -> Result<(String, u64)> {
    let digest = kitchen_downloads::sha256_file(path).map_err(|e| anyhow!("{}: {e}", path.display()))?;
    let len = std::fs::metadata(path)?.len();
    Ok((digest, len))
}
