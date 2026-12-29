//! The sorter programs this version runs: found, and installed. What a source build, an install and
//! the command line share is in [`super::released`] (not in a browser).

use std::path::PathBuf;

/// The sorter program that runs `sorter` (`kilosort4`): its variable, else next to this program
/// (a source build puts them in one folder), else the one installed for this version (dspk-hub:
/// what `dspk sorters install` and this app's Install button install). Not in a browser.
pub fn locate(sorter: &str) -> Option<PathBuf> {
    #[cfg(not(target_family = "wasm"))]
    {
        let exe = std::env::current_exe().ok();
        super::released::locate_for(sorter, env!("CARGO_PKG_VERSION"), exe.as_deref()).map(|(_, path)| path)
    }
    #[cfg(target_family = "wasm")]
    {
        let _ = sorter;
        None
    }
}

/// Downloads this version's sorter programs for this computer from the GitHub release, each
/// checked against its manifest (SHA-256 and size), into the user data folder; their paths.
pub fn install() -> Result<Vec<PathBuf>, String> {
    #[cfg(not(target_family = "wasm"))]
    {
        super::released::install_all(env!("CARGO_PKG_VERSION"), true).map_err(|e| format!("{e:#}"))
    }
    #[cfg(target_family = "wasm")]
    Err("sorters run in the desktop app or on a server".into())
}
