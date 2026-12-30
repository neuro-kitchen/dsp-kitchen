//! `dspk-cli`: a thin command line over the dspk crates. Each command lives in its own
//! module with its own arguments; this file only parses and dispatches.

use clap::{Parser, Subcommand};
use dspk_cli::{commands, style};
use dspk_ops::base::ComputeTarget;

#[derive(Parser, Debug)]
#[command(
    name = "dspk",
    version,
    about = "dspk from the command line: pipelines, devices, recordings, detection, sorting, benchmarks, streaming, model hub",
    styles = style::clap_styles()
)]
struct Cli {
    /// Compute runtime: wgpu, cpu, cuda or hip, among those compiled in (default: the first
    /// compiled in, GPUs first; `doctor` shows which work on this machine)
    #[arg(long, global = true, env = dspk_ops::base::compute::RUNTIME_ENV)]
    runtime: Option<String>,

    /// Show debug logs (runtimes, transport)
    #[arg(short, long, global = true)]
    verbose: bool,

    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Run a pipeline spec (.json or .toml) over its inputs, or inputs given here
    Run(commands::run::RunArgs),
    /// Check a pipeline spec, or print the spec's JSON Schema
    Spec(commands::spec::SpecArgs),
    /// What this build can do here: version, features, runtimes and their devices
    Doctor,
    /// Tune this machine's devices ahead of time, so first runs don't stop to benchmark
    Autotune(commands::autotune::AutotuneArgs),
    /// Launch geometries the selected runtime gives for a channels × samples buffer
    Inspect(commands::inspect::InspectArgs),
    /// Open a recording (any format dspk-io reads) and report its layout and read speed
    Open(commands::open::OpenArgs),
    /// Show a probe layout preset
    Probe(commands::probe::ProbeArgs),
    /// Detect spikes in a whole recording and write them as a sorting (one unit per channel)
    Detect(commands::detect::DetectArgs),
    /// Spike-sort a recording (Kilosort4, EMUsort, MountainSort 5, SpyKING CIRCUS 2, Tridesclous 2)
    /// with the sorter's separate program (one per family; `dspk sorters install`)
    Sort(commands::sort::SortArgs),
    /// The sorter programs `sort` runs: install them, or show which ones are used
    Sorters(commands::sorters::SortersArgs),
    /// Convert a sorting between formats (Phy, .sorting.zarr, NWB units)
    Convert(commands::convert::ConvertArgs),
    /// Write a synthetic recording (noise, line noise, drifting units)
    Generate(commands::generate::GenerateArgs),
    /// Time processing on the selected runtime
    Benchmark(commands::benchmark::BenchmarkArgs),
    /// Run a device (live source, causal chain, taps, recording) or direct one as a client
    #[cfg(feature = "device")]
    Device(commands::device::DeviceArgs),
    /// Give an agent this folder's recordings and sortings as tools (MCP over stdin and stdout), with
    /// no window open
    Mcp(commands::mcp::McpArgs),
    /// Serve a recording over QUIC (signal and views)
    Serve(commands::net::serve::ServeArgs),
    /// Receive a served recording: throughput, latency, optional save
    Receive(commands::net::receive::ReceiveArgs),
    /// Who may connect to `serve`: enroll, revoke, list clients (certificates from the server's
    /// own authority)
    Clients(commands::net::clients::ClientsArgs),
    /// Pair this computer with a `serve` server using a one-time code: it gets its certificate,
    /// no file to hand over
    Pair(commands::net::pair::PairArgs),
    /// Work with a `serve` server: info, files, sort on it, status, logs, stop
    Remote(commands::net::remote::RemoteArgs),
    /// Published model and sorter artifacts: list, info, pull, verify, remove, clean
    #[cfg(feature = "hub")]
    Hub(commands::hub::HubArgs),
}

impl Cli {
    /// The runtime asked for (checked to be compiled in), else the first compiled-in one.
    fn target(&self) -> anyhow::Result<ComputeTarget> {
        Ok(match &self.runtime {
            Some(name) => ComputeTarget::parse(name)?.checked()?,
            None => ComputeTarget::from_env()?,
        })
    }
}

/// Log level when `--verbose` is not given: warnings only, so runtime chatter (e.g. GPU adapter
/// details) does not bury the command's output.
const DEFAULT_LOG_LEVEL: tracing::Level = tracing::Level::WARN;

#[tokio::main]
async fn main() {
    // dspk's names on the wire, before any authority or connection is made
    dspk_stream::init();
    let cli = Cli::parse();
    // `doctor` reports each runtime that cannot open a device itself: the runtimes' own warnings
    // about it would only repeat that
    let quiet = if matches!(cli.command, Command::Doctor) { tracing::Level::ERROR } else { DEFAULT_LOG_LEVEL };
    let level = if cli.verbose { tracing::Level::DEBUG } else { quiet };
    let logs = tracing_subscriber::fmt().with_max_level(level);
    // `mcp`: stdout is the protocol's
    if matches!(cli.command, Command::Mcp(_)) {
        logs.with_writer(std::io::stderr).init();
    } else {
        logs.init();
    }
    let mut status = 0;
    if let Err(e) = dispatch(&cli).await {
        anstream::eprintln!("{} {e}", style::paint(style::ERROR, "error:"));
        for cause in e.chain().skip(1) {
            anstream::eprintln!("  {} {cause}", style::paint(style::DIM, "caused by:"));
        }
        status = 1;
    }
    // Results are written: no device teardown, which can crash or deadlock in the GPU driver
    dspk_ops::base::compute::exit_now(status);
}

async fn dispatch(cli: &Cli) -> anyhow::Result<()> {
    match &cli.command {
        Command::Run(args) => commands::run::run(cli.runtime.as_deref(), args).await,
        Command::Spec(args) => commands::spec::run(args),
        Command::Doctor => commands::doctor::run(),
        Command::Autotune(args) => commands::autotune::run(args),
        Command::Inspect(args) => commands::inspect::run(cli.target()?, args),
        Command::Open(args) => commands::open::run(args),
        Command::Probe(args) => commands::probe::run(args),
        Command::Detect(args) => commands::detect::run(cli.target()?, args),
        Command::Sort(args) => commands::sort::run(cli.runtime.as_deref(), cli.verbose, args),
        Command::Sorters(args) => commands::sorters::run(args),
        Command::Convert(args) => commands::convert::run(args),
        Command::Generate(args) => commands::generate::run(args),
        Command::Benchmark(args) => commands::benchmark::run(cli.target()?, args),
        #[cfg(feature = "device")]
        Command::Device(args) => commands::device::run(args).await,
        Command::Mcp(args) => commands::mcp::run(args).await,
        Command::Serve(args) => commands::net::serve::run(args).await,
        Command::Receive(args) => commands::net::receive::run(args).await,
        Command::Clients(args) => commands::net::clients::run(args),
        Command::Pair(args) => commands::net::pair::run(args).await,
        Command::Remote(args) => commands::net::remote::run(args).await,
        #[cfg(feature = "hub")]
        Command::Hub(args) => commands::hub::run(args),
    }
}
