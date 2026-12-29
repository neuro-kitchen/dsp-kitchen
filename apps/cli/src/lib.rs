//! The `dspk` command line. The binary is `src/main.rs`; this library exposes its commands and
//! terminal helpers so other programs reuse them (the sorter programs take their recording and output
//! arguments and its progress bar from here).

pub mod commands;
/// The sorter programs: found, installed and described for `dspk sort`, `dspk sorters` and `serve`.
pub use dspk_electrophysiology::sorting::released as sorters_program;
/// Progress on the terminal or as JSON lines: shared with the sorter programs ([`dspk_sorter_cli::progress`]).
pub use dspk_sorter_cli::progress;
/// Terminal styles: shared with the sorter programs ([`dspk_sorter_cli::style`]).
pub use dspk_sorter_cli::style;
