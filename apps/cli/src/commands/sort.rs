//! `sort`: runs the sorter program of the sorter named (`dspk-sort-kilosort` for Kilosort4 and
//! EMUsort, GPL-3.0; `dspk-sort-ms5`; `dspk-sort-si`) as a separate process with the arguments
//! given here, so this command line stays MIT OR Apache-2.0. `dspk sorters install` downloads the
//! programs; a source build finds them next to `dspk`.

use std::ffi::OsString;

use crate::sorters_program as sorters;
use anyhow::{Context, bail};
use clap::Args;
use dspk_electrophysiology::sorting::Launcher;

#[derive(Args, Debug)]
pub struct SortArgs {
    /// The sorter (kilosort4, emusort, mountainsort5, spykingcircus2, tridesclous2) and its
    /// arguments, passed to its program (`dspk sort kilosort4 --help` lists them)
    #[arg(trailing_var_arg = true, allow_hyphen_values = true, required = true, value_name = "SORTER ARGS")]
    args: Vec<OsString>,
}

pub fn run(runtime: Option<&str>, verbose: bool, args: &SortArgs) -> anyhow::Result<()> {
    let version = env!("CARGO_PKG_VERSION");
    let caller = std::env::current_exe().ok();
    let sorter = args.args.first().and_then(|a| a.to_str()).unwrap_or_default();
    let Some(entry) = sorters::program_of(sorter) else {
        bail!("`{sorter}` is no sorter: {}", sorters::all_sorters().collect::<Vec<_>>().join(", "));
    };
    let Some((_, program)) = sorters::locate_for(sorter, version, caller.as_deref()) else {
        bail!(
            "{sorter} runs in a separate program, {} {version} ({}), not installed here: \
             run `dspk sorters install` to download it, or set {} to an executable",
            entry.release.name,
            entry.license,
            entry.release.bin_env
        );
    };
    let launcher = Launcher { runtime: runtime.map(str::to_string), verbose, ..Launcher::new(&program) };
    // On this terminal: the program draws its own progress, and Ctrl+C reaches it
    let status = launcher
        .command_as_typed(&args.args)
        .status()
        .with_context(|| format!("failed to run {}", program.display()))?;
    if !status.success() {
        // The sorter has reported its own error; keep its exit code
        std::process::exit(status.code().unwrap_or(1));
    }
    Ok(())
}
