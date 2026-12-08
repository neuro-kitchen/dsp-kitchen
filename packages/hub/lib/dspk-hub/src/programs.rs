//! dsp-kitchen's released programs (the sorter programs), installed, found, listed, verified
//! and removed by kitchen's [`kitchen_downloads::programs`], the same for every app. Here: the
//! data folder and release URL dsp-kitchen uses, and errors as `anyhow`.

use std::path::PathBuf;

use anyhow::Result;

pub use kitchen_downloads::programs::{
    Installed, ReleaseAsset, ReleaseManifest, ReleasedProgram, host_target, install_dir, installed, installed_versions,
    locate, program_file_name, release_url, remove, verify,
};

/// The app's data folder name.
pub const APP: &str = "dspk";
/// Environment variable replacing the user data folder dspk installs programs into.
pub const DATA_DIR_ENV: &str = "DSPK_DATA_DIR";
/// Where releases are downloaded from: `<base>/v<version>/<file>`.
pub const RELEASE_BASE_URL: &str = "https://github.com/neuro-kitchen/dsp-kitchen/releases/download";

/// dsp-kitchen's data folder (`DSPK_DATA_DIR`, else the user data folder's `dspk`).
pub fn data_dir() -> PathBuf {
    let probe = ReleasedProgram {
        name: "",
        bin_env: "",
        manifest_file: "",
        release_url_env: "",
        release_base_url: RELEASE_BASE_URL,
        app: APP,
        data_dir_env: DATA_DIR_ENV,
        folder: "",
    };
    kitchen_downloads::programs::data_dir(&probe)
}

/// `program`'s manifest of `version`'s release.
pub fn fetch_manifest(program: &ReleasedProgram, version: &str) -> Result<ReleaseManifest> {
    kitchen_downloads::programs::fetch_manifest(program, version).map_err(anyhow::Error::msg)
}

/// Installs `program`'s `version` for this platform, verified against its release manifest.
pub fn install(program: &ReleasedProgram, version: &str) -> Result<PathBuf> {
    kitchen_downloads::programs::install(program, version, &mut |_, _| {}).map_err(anyhow::Error::msg)
}

