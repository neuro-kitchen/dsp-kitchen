//! The sorter programs: one per sorter family, each released as files of every GitHub release and
//! run as a separate process (so a GPL-3.0 sorter is never linked into dspk), each with its own
//! manifest (dspk-hub's [`ReleasedProgram`]).

use dspk_hub::programs::ReleasedProgram;

/// A sorter program: how it is released, the sorters it runs (its subcommands), its licence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SorterProgram {
    pub release: ReleasedProgram,
    pub sorters: &'static [&'static str],
    pub license: &'static str,
}

/// The environment variable replacing the release URL of every sorter program (a mirror, or
/// `file://` for offline installs and tests).
pub const RELEASE_URL_ENV: &str = "DSPK_SORTERS_RELEASE_URL";

/// Every sorter program, in menu order of their sorters.
pub const PROGRAMS: [SorterProgram; 3] = [
    SorterProgram {
        release: ReleasedProgram {
            name: "dspk-sort-kilosort",
            bin_env: "DSPK_SORT_KILOSORT_BIN",
            manifest_file: "dspk-sort-kilosort-manifest.json",
            release_url_env: RELEASE_URL_ENV,
            release_base_url: dspk_hub::programs::RELEASE_BASE_URL,
            app: dspk_hub::programs::APP,
            data_dir_env: dspk_hub::programs::DATA_DIR_ENV,
            folder: "sorters",
        },
        sorters: &["kilosort4", "emusort"],
        license: "GPL-3.0-only",
    },
    SorterProgram {
        release: ReleasedProgram {
            name: "dspk-sort-ms5",
            bin_env: "DSPK_SORT_MS5_BIN",
            manifest_file: "dspk-sort-ms5-manifest.json",
            release_url_env: RELEASE_URL_ENV,
            release_base_url: dspk_hub::programs::RELEASE_BASE_URL,
            app: dspk_hub::programs::APP,
            data_dir_env: dspk_hub::programs::DATA_DIR_ENV,
            folder: "sorters",
        },
        sorters: &["mountainsort5"],
        license: "Apache-2.0",
    },
    SorterProgram {
        release: ReleasedProgram {
            name: "dspk-sort-si",
            bin_env: "DSPK_SORT_SI_BIN",
            manifest_file: "dspk-sort-si-manifest.json",
            release_url_env: RELEASE_URL_ENV,
            release_base_url: dspk_hub::programs::RELEASE_BASE_URL,
            app: dspk_hub::programs::APP,
            data_dir_env: dspk_hub::programs::DATA_DIR_ENV,
            folder: "sorters",
        },
        sorters: &["spykingcircus2", "tridesclous2"],
        license: "MIT OR Apache-2.0",
    },
];

/// The program that runs `sorter` (`kilosort4`).
pub fn program_of(sorter: &str) -> Option<&'static SorterProgram> {
    PROGRAMS.iter().find(|p| p.sorters.contains(&sorter))
}

/// Every sorter of every program, in menu order.
pub fn all_sorters() -> impl Iterator<Item = &'static str> {
    PROGRAMS.iter().flat_map(|p| p.sorters.iter().copied())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_sorter_has_one_program() {
        let all: Vec<&str> = all_sorters().collect();
        assert_eq!(all, ["kilosort4", "emusort", "mountainsort5", "spykingcircus2", "tridesclous2"]);
        assert_eq!(program_of("emusort").map(|p| p.release.name), Some("dspk-sort-kilosort"));
        assert!(program_of("nope").is_none());
    }
}
