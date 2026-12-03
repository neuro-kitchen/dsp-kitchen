//! The `dspk` command line. The binary is `src/main.rs`; this library exposes its commands and
//! terminal helpers so other programs reuse them (the sorter programs take their recording and output
//! arguments and its progress bar from here).

pub mod commands;
/// Progress on the terminal or as JSON lines: shared with the sorter programs ([`dspk_sorter_cli::progress`]).
pub use dspk_sorter_cli::progress;
/// The sorter programs (dspk-sorter-cli's table on dspk-hub's installer): found, installed and
/// described for `dspk sort`, `dspk sorters` and `serve`.
pub mod sorters_program {
    use std::path::{Path, PathBuf};

    use dspk_hub::programs;
    pub use dspk_hub::programs::data_dir;
    pub use dspk_sorter_cli::programs::{PROGRAMS, RELEASE_URL_ENV, SorterProgram, all_sorters, program_of};

    /// The program that runs `sorter`, where it is (its variable, next to `beside`, installed).
    pub fn locate_for(sorter: &str, version: &str, beside: Option<&Path>) -> Option<(&'static SorterProgram, PathBuf)> {
        let p = program_of(sorter)?;
        programs::locate(&p.release, version, beside).map(|path| (p, path))
    }

    /// Every sorter program found, in table order.
    pub fn located(version: &str, beside: Option<&Path>) -> Vec<(&'static SorterProgram, PathBuf)> {
        PROGRAMS.iter().filter_map(|p| programs::locate(&p.release, version, beside).map(|path| (p, path))).collect()
    }

    /// Installs every program of `version` (each checked against its manifest); their paths.
    pub fn install_all(version: &str, force: bool) -> anyhow::Result<Vec<PathBuf>> {
        PROGRAMS
            .iter()
            .map(|p| match (programs::installed(&p.release, version), force) {
                (Some(path), false) => Ok(path),
                _ => programs::install(&p.release, version),
            })
            .collect()
    }

    /// Where installs of `version` go (one folder for every program).
    pub fn install_dir(version: &str) -> PathBuf {
        programs::install_dir(&PROGRAMS[0].release, version)
    }

    /// The release folder `version` is downloaded from.
    pub fn release_url(version: &str) -> String {
        programs::release_url(&PROGRAMS[0].release, version)
    }

    /// One `describe` document for every program found: each program's own, its sorters
    /// gathered (each with its `program`) in table order.
    pub fn describe_all(version: &str, beside: Option<&Path>) -> anyhow::Result<serde_json::Value> {
        let found = located(version, beside);
        anyhow::ensure!(!found.is_empty(), "no sorter program found: `dspk sorters install`");
        let mut sorters = Vec::new();
        let mut names = Vec::new();
        for (p, path) in &found {
            let out = std::process::Command::new(path).arg("describe").output()?;
            anyhow::ensure!(
                out.status.success(),
                "{} describe: {}",
                p.release.name,
                String::from_utf8_lossy(&out.stderr).trim()
            );
            let doc: serde_json::Value = serde_json::from_slice(&out.stdout)?;
            for mut s in doc["sorters"].as_array().cloned().unwrap_or_default() {
                s["program"] = serde_json::Value::String(p.release.name.to_string());
                sorters.push(s);
            }
            names.push(p.release.name);
        }
        Ok(serde_json::json!({"interface": 1, "version": version, "programs": names, "sorters": sorters}))
    }
}
/// Terminal styles: shared with the sorter programs ([`dspk_sorter_cli::style`]).
pub use dspk_sorter_cli::style;
