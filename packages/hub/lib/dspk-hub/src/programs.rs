//! Programs released as files of a GitHub release, separate from the crates that run them (for
//! their licence: a GPL-3.0 program is run, never linked). Which programs exist is the caller's
//! ([`ReleasedProgram`]); this module installs, verifies and finds them.
//!
//! [`install`] downloads this platform's build into `<data dir>/<folder>/<version>/` and verifies it
//! against the release's manifest (file, SHA-256 and size per platform) before it is committed;
//! [`locate`] finds an installed or bundled one.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};

use crate::download::build_http_client;

/// A program released with each version: its file name (plus [`std::env::consts::EXE_SUFFIX`]), the
/// environment variable naming an executable to use instead, the manifest file of a release, the
/// environment variable replacing the release URL, and the data folder installs go to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReleasedProgram {
    pub name: &'static str,
    pub bin_env: &'static str,
    pub manifest_file: &'static str,
    pub release_url_env: &'static str,
    pub folder: &'static str,
}

/// Environment variable replacing the user data folder dspk installs programs into.
pub const DATA_DIR_ENV: &str = "DSPK_DATA_DIR";
/// Where releases are downloaded from: `<base>/v<version>/<file>`.
pub const RELEASE_BASE_URL: &str = "https://github.com/neuro-kitchen/dsp-kitchen/releases/download";

/// One platform's build in a release.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReleaseAsset {
    /// File name in the release.
    pub file: String,
    pub sha256: String,
    pub size: u64,
}

/// A release's manifest: the builds of one version, keyed by target triple.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct ReleaseManifest {
    pub version: String,
    pub assets: BTreeMap<String, ReleaseAsset>,
}

/// The target triple of the builds this platform runs, if releases include one.
pub fn host_target() -> Option<&'static str> {
    match (std::env::consts::OS, std::env::consts::ARCH) {
        ("linux", "x86_64") => Some("x86_64-unknown-linux-gnu"),
        ("windows", "x86_64") => Some("x86_64-pc-windows-msvc"),
        ("macos", "aarch64") => Some("aarch64-apple-darwin"),
        _ => None,
    }
}

/// `program`'s file name on this platform.
pub fn program_file_name(program: &ReleasedProgram) -> String {
    format!("{}{}", program.name, std::env::consts::EXE_SUFFIX)
}

/// `$DSPK_DATA_DIR`, else `<user data dir>/dspk` (`~/.local/share/dspk` on Linux,
/// `~/Library/Application Support/dspk` on macOS, `%LOCALAPPDATA%\dspk` on Windows).
pub fn data_dir() -> PathBuf {
    if let Ok(dir) = std::env::var(DATA_DIR_ENV)
        && !dir.trim().is_empty()
    {
        return PathBuf::from(dir.trim());
    }
    let base = dirs::data_local_dir()
        .or_else(|| dirs::home_dir().map(|h| h.join(".local").join("share")))
        .unwrap_or_else(|| PathBuf::from(".local/share"));
    base.join("dspk")
}

/// Where [`install`] puts `program`'s `version`.
pub fn install_dir(program: &ReleasedProgram, version: &str) -> PathBuf {
    data_dir().join(program.folder).join(version)
}

/// The installed `program` of `version`, if present.
pub fn installed(program: &ReleasedProgram, version: &str) -> Option<PathBuf> {
    let path = install_dir(program, version).join(program_file_name(program));
    path.is_file().then_some(path)
}

/// The `program` to run for `version`: its environment variable ([`ReleasedProgram::bin_env`]),
/// else one next to `beside` (the calling executable: a source build puts them in the same
/// folder), else the installed one.
pub fn locate(program: &ReleasedProgram, version: &str, beside: Option<&Path>) -> Option<PathBuf> {
    if let Ok(path) = std::env::var(program.bin_env)
        && !path.trim().is_empty()
    {
        return Some(PathBuf::from(path.trim()));
    }
    if let Some(dir) = beside.and_then(Path::parent) {
        let path = dir.join(program_file_name(program));
        if path.is_file() {
            return Some(path);
        }
    }
    installed(program, version)
}

/// The release folder URL of `version` (under the program's release URL variable when set).
pub fn release_url(program: &ReleasedProgram, version: &str) -> String {
    let base = std::env::var(program.release_url_env)
        .ok()
        .filter(|b| !b.trim().is_empty())
        .unwrap_or_else(|| RELEASE_BASE_URL.to_string());
    format!("{}/v{version}", base.trim().trim_end_matches('/'))
}

/// Downloads and parses `program`'s manifest of `version`'s release.
pub fn fetch_manifest(program: &ReleasedProgram, version: &str) -> Result<ReleaseManifest> {
    let url = format!("{}/{}", release_url(program, version), program.manifest_file);
    let text = match url.strip_prefix("file://") {
        Some(path) => std::fs::read_to_string(path).with_context(|| format!("no manifest at {url}"))?,
        None => build_http_client(Duration::from_secs(30))?
            .get(&url)
            .send()
            .with_context(|| format!("HTTP GET failed for {url}"))?
            .error_for_status()
            .with_context(|| format!("no manifest at {url} (is v{version} released with {}?)", program.name))?
            .text()
            .with_context(|| format!("failed to read {url}"))?,
    };
    let manifest: ReleaseManifest =
        serde_json::from_str(&text).with_context(|| format!("{url} is not a release manifest"))?;
    if manifest.version != version {
        bail!("{url} describes version {}, not {version}", manifest.version);
    }
    Ok(manifest)
}

/// Installs `program`'s `version` for this platform: fetches the release manifest, downloads this
/// platform's build, verifies its SHA-256 and size, and makes it executable. Returns the installed
/// path.
pub fn install(program: &ReleasedProgram, version: &str) -> Result<PathBuf> {
    let Some(target) = host_target() else {
        bail!(
            "no {} build is released for {} {}; build it from source",
            program.name,
            std::env::consts::OS,
            std::env::consts::ARCH
        );
    };
    let manifest = fetch_manifest(program, version)?;
    let Some(asset) = manifest.assets.get(target) else {
        bail!("release v{version} has no {} build for {target}", program.name);
    };
    let dest = install_dir(program, version).join(program_file_name(program));
    let url = format!("{}/{}", release_url(program, version), asset.file);
    // kitchen-downloads: committed only when its SHA-256 and size match
    kitchen_downloads::fetch(&url, &dest, &asset.sha256, asset.size, &mut |_, _| {}, None)
        .map_err(anyhow::Error::msg)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&dest, std::fs::Permissions::from_mode(0o755))
            .with_context(|| format!("failed to make {} executable", dest.display()))?;
    }
    Ok(dest)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn manifest_round_trips() {
        let mut manifest = ReleaseManifest { version: "0.0.4".into(), ..Default::default() };
        manifest.assets.insert(
            "x86_64-unknown-linux-gnu".into(),
            ReleaseAsset { file: "program-x86_64-unknown-linux-gnu".into(), sha256: "ab".repeat(32), size: 42 },
        );
        let text = serde_json::to_string(&manifest).unwrap();
        assert_eq!(serde_json::from_str::<ReleaseManifest>(&text).unwrap(), manifest);
    }

    const TEST_PROGRAM: ReleasedProgram = ReleasedProgram {
        name: "dspk-hub-test-program",
        bin_env: "DSPK_HUB_TEST_PROGRAM_BIN",
        manifest_file: "dspk-hub-test-manifest.json",
        release_url_env: "DSPK_HUB_TEST_RELEASE_URL",
        folder: "test-programs",
    };

    #[test]
    fn locate_prefers_the_program_beside_the_caller() {
        let dir = std::env::temp_dir().join(format!("dspk-hub-locate-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let program = dir.join(program_file_name(&TEST_PROGRAM));
        std::fs::write(&program, b"").unwrap();
        let caller = dir.join("dspk");
        // Only when the environment does not name one
        if std::env::var(TEST_PROGRAM.bin_env).is_err() {
            assert_eq!(locate(&TEST_PROGRAM, "0.0.0-test", Some(&caller)), Some(program.clone()));
        }
        std::fs::remove_file(&program).unwrap();
        std::fs::remove_dir(&dir).unwrap();
    }
}
