//! `sorters`: the sorter programs `dspk sort` runs (one per sorter family) — install this
//! version's builds from the GitHub release (each verified against its manifest's SHA-256 and size)
//! or show which ones are used.

use crate::sorters_program as sorters;
use clap::{Args, Subcommand};

use crate::style::{self, paint};

#[derive(Subcommand, Debug)]
enum SortersCommand {
    /// Download and verify every sorter program for this version and platform
    Install {
        /// Download again even when installed
        #[arg(long)]
        force: bool,
    },
    /// Which sorter programs `dspk sort` runs, and where installs go
    Status,
}

#[derive(Args, Debug)]
pub struct SortersArgs {
    #[command(subcommand)]
    command: SortersCommand,
}

pub fn run(args: &SortersArgs) -> anyhow::Result<()> {
    let version = env!("CARGO_PKG_VERSION");
    match &args.command {
        SortersCommand::Install { force } => {
            println!("sorter programs {version} from {} …", sorters::release_url(version));
            for path in sorters::install_all(version, *force)? {
                println!("{} {}", paint(style::OK, "ok"), path.display());
            }
            println!(
                "{}",
                paint(
                    style::DIM,
                    "dspk-sort-kilosort is GPL-3.0 (Kilosort4, EMUsort); `<program> licenses` lists each program's licences"
                )
            );
        }
        SortersCommand::Status => {
            let caller = std::env::current_exe().ok();
            for p in &sorters::PROGRAMS {
                match dspk_hub::programs::locate(&p.release, version, caller.as_deref()) {
                    Some(path) => println!(
                        "{} {} ({}): {}",
                        paint(style::HEADING, p.release.name),
                        p.sorters.join(", "),
                        p.license,
                        path.display()
                    ),
                    None => println!("{} not installed: `dspk sorters install`", paint(style::WARN, p.release.name)),
                }
            }
            println!("{} {}", paint(style::HEADING, "installs go to"), sorters::install_dir(version).display());
        }
    }
    Ok(())
}
