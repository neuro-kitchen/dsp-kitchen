//! The `dspk` command line. The binary is `src/main.rs`; this library exposes its commands and
//! terminal helpers so other programs reuse them (`dspk-cli-sorter` takes its recording and output
//! arguments and its progress bar from here).

pub mod commands;
pub mod progress;
/// The sorter program: dspk-synapse's description of it ([`dspk_synapse::catalog::SORTER_PROGRAM`])
/// on dspk-hub's installer, under the names the CLI has always used.
pub mod sorters_program {
    use std::path::{Path, PathBuf};

    use dspk_hub::programs;
    use dspk_synapse::catalog::SORTER_PROGRAM as PROGRAM;

    pub use dspk_hub::programs::data_dir;

    /// The environment variable naming a sorter program to run instead of looking for one.
    pub const SORTERS_BIN_ENV: &str = PROGRAM.bin_env;

    pub fn installed(version: &str) -> Option<PathBuf> {
        programs::installed(&PROGRAM, version)
    }

    pub fn locate(version: &str, beside: Option<&Path>) -> Option<PathBuf> {
        programs::locate(&PROGRAM, version, beside)
    }

    pub fn install(version: &str) -> anyhow::Result<PathBuf> {
        programs::install(&PROGRAM, version)
    }

    pub fn install_dir(version: &str) -> PathBuf {
        programs::install_dir(&PROGRAM, version)
    }

    pub fn release_url(version: &str) -> String {
        programs::release_url(&PROGRAM, version)
    }
}
pub mod style;
