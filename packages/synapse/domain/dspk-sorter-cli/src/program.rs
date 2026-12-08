//! The `main` of every sorter program, on synapse's sorter contract: a program is its table entry
//! ([`crate::programs::SorterProgram`]), its sorters ([`Sorter`]) and its licence texts; this module
//! is the rest. Its command line (the sorter protocol, interface 1):
//!
//! ```text
//! <program> describe                       JSON: program, version, licence; per sorter its parameters
//! <program> licenses                       the licence texts that travel with the program
//! <program> [--runtime R] [--progress json] <sorter> <recording> [--source ID] [--probe P] …
//!           -o <out>.sorting.zarr [--show-config] [--<parameter> VALUE …]
//! ```
//!
//! With `--progress json`, stdout carries one JSON object per line (`progress` events, then `done`
//! or `error`); logs go to stderr; the exit status is 0 when the sorting is written.

use std::time::Instant;

use clap::{Arg, ArgAction, ArgMatches, Args, Command, FromArgMatches};
use dspk_ops::base::ComputeTarget;
use dspk_synapse::sorter::{Sorter, SorterInfo};
use serde_json::{Value, json};

use crate::flags::{self, Leaf};
use crate::programs::SorterProgram;
use crate::progress::{RunProgress, json_line};
use crate::recording::{OutputArgs, RecordingArgs};
use crate::style;

/// The interface version of `describe` and the command line.
pub const INTERFACE: u64 = 1;

/// A program: its table entry, its sorters, the licence texts it ships (`(title, text)`) and its
/// notice.
pub struct Program<'a> {
    pub entry: &'static SorterProgram,
    pub about: &'static str,
    pub sorters: &'a [&'a dyn Sorter],
    pub licenses: &'a [(&'a str, &'a str)],
    pub notice: &'a str,
}

/// Log level when `--verbose` is not given (as `dspk`).
const DEFAULT_LOG_LEVEL: tracing::Level = tracing::Level::WARN;

fn command(program: &Program<'_>, infos: &[(SorterInfo, Vec<Leaf>)]) -> Command {
    let mut cmd =
        Command::new(program.entry.release.name)
            .version(env!("CARGO_PKG_VERSION"))
            .about(program.about)
            .styles(style::clap_styles())
            .subcommand_required(true)
            .arg(Arg::new("runtime").long("runtime").global(true).env(dspk_ops::base::compute::RUNTIME_ENV).help(
                "Compute runtime: wgpu, cpu, cuda or hip, among those compiled in (default: the first, GPUs first)",
            ))
            .arg(
                Arg::new("verbose")
                    .short('v')
                    .long("verbose")
                    .global(true)
                    .action(ArgAction::SetTrue)
                    .help("Show debug logs"),
            )
            .arg(
                Arg::new("progress")
                    .long("progress")
                    .global(true)
                    .value_parser(["bar", "json"])
                    .default_value("bar")
                    .help("How progress is reported: `bar` (stderr) or `json` (one JSON object per line on stdout)"),
            )
            .subcommand(Command::new("describe").about("This program and every parameter of its sorters, as JSON"))
            .subcommand(Command::new("licenses").about("Licences of the sorters in this program"));
    for (info, leaves) in infos {
        let mut sub = Command::new(info.name).about(info.about);
        sub = RecordingArgs::augment_args(sub);
        sub = OutputArgs::augment_args(sub);
        sub = sub.arg(
            Arg::new("show_config")
                .long("show-config")
                .action(ArgAction::SetTrue)
                .help("Print every parameter of the run and exit"),
        );
        for (name, help) in info.files {
            sub = sub.arg(Arg::new(*name).long(name.replace('_', "-")).help(*help));
        }
        for leaf in leaves {
            let mut a =
                Arg::new(leaf.id.clone()).long(leaf.flag.trim_start_matches("--").to_string()).help(leaf.help.clone());
            let d = flags::default_text(leaf);
            if !d.is_empty() {
                a = a.help(format!("{} [default: {d}]", leaf.help).trim().to_string());
            }
            sub = sub.arg(a);
        }
        cmd = cmd.subcommand(sub);
    }
    cmd
}

/// The `describe` document.
pub fn describe(program: &Program<'_>) -> Value {
    let sorters: Vec<Value> = program
        .sorters
        .iter()
        .map(|s| {
            let info = s.info();
            let leaves = flags::leaves(&info.parameters, &info.defaults);
            let names: Vec<&str> = leaves.iter().map(|l| l.id.as_str()).collect();
            let parameters: Vec<Value> = leaves
                .iter()
                .map(|l| {
                    let switch = l.default.is_boolean();
                    json!({
                        "stage": crate::stages::stage_of(&l.id),
                        "enables": crate::stages::enables(&l.id, switch, &names),
                        "name": l.id,
                        "flag": l.flag,
                        "help": l.help,
                        "default": match &l.default { Value::Null => Value::Null, d => d.clone() },
                        "choices": l.choices,
                        "list": matches!(l.kind, flags::Kind::List(_)),
                    })
                })
                .collect();
            json!({
                "name": info.name,
                "title": info.title,
                "about": info.about,
                "citation": info.citation,
                "license": info.license,
                // The stages its parameters are grouped in, in the order a sort runs them
                "stages": crate::stages::STAGES.iter().map(|(s, _)| *s).chain(["Other"]).collect::<Vec<_>>(),
                "input": info.input,
                "parameters": parameters,
                "schema": info.parameters,
                "defaults": info.defaults,
            })
        })
        .collect();
    json!({
        "program": program.entry.release.name,
        "version": env!("CARGO_PKG_VERSION"),
        "license": program.entry.license,
        "interface": INTERFACE,
        "run": format!("{} --progress json <sorter> <recording> [--source ID] [--probe PRESET] -o <out>.sorting.zarr [--<parameter> VALUE …]", program.entry.release.name),
        "sorters": sorters,
    })
}

/// The parameters of a run: the flags given (others take the sorter's defaults) and the files.
fn parameters(info: &SorterInfo, leaves: &[Leaf], m: &ArgMatches) -> anyhow::Result<Value> {
    let mut params = json!({});
    for leaf in leaves {
        if let Some(text) = m.get_one::<String>(&leaf.id) {
            let v = flags::value(leaf, text).map_err(anyhow::Error::msg)?;
            flags::set(&mut params, leaf, v);
        }
    }
    for (name, _) in info.files {
        if let Some(path) = m.get_one::<String>(name) {
            params[*name] = Value::String(path.clone());
        }
    }
    Ok(params)
}

/// The sorting's summary as the last JSON line (`--progress json`).
fn done_line(json: bool, units: usize, spikes: usize, seconds: f64, output: &std::path::Path) {
    if json {
        json_line(&json!({"event": "done", "units": units, "spikes": spikes, "seconds": seconds, "output": output}));
    }
}

/// Runs `program` with the process's arguments, and exits.
pub fn main(program: Program<'_>) -> ! {
    let infos: Vec<(SorterInfo, Vec<Leaf>)> = program
        .sorters
        .iter()
        .map(|s| {
            let info = s.info();
            let leaves = flags::leaves(&info.parameters, &info.defaults);
            (info, leaves)
        })
        .collect();
    let m = command(&program, &infos).get_matches();
    let json = m.get_one::<String>("progress").is_some_and(|p| p == "json");
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_max_level(if m.get_flag("verbose") { tracing::Level::DEBUG } else { DEFAULT_LOG_LEVEL })
        .init();
    let status = match dispatch(&program, &infos, &m, json) {
        Ok(()) => 0,
        Err(e) => {
            if json {
                json_line(&json!({"event": "error", "message": format!("{e:#}")}));
            }
            anstream::eprintln!("{} {e}", style::paint(style::ERROR, "error:"));
            for cause in e.chain().skip(1) {
                anstream::eprintln!("  {} {cause}", style::paint(style::DIM, "caused by:"));
            }
            1
        }
    };
    // Results are written: no device teardown, which can crash or deadlock in the GPU driver
    dspk_ops::base::compute::exit_now(status)
}

fn dispatch(
    program: &Program<'_>,
    infos: &[(SorterInfo, Vec<Leaf>)],
    m: &ArgMatches,
    json: bool,
) -> anyhow::Result<()> {
    match m.subcommand() {
        Some(("describe", _)) => {
            println!("{}", serde_json::to_string_pretty(&describe(program))?);
            Ok(())
        }
        Some(("licenses", _)) => {
            print!("{}", program.notice);
            for (title, text) in program.licenses {
                println!("\n---\n\n{title}\n\n{text}");
            }
            Ok(())
        }
        Some((name, sub)) => {
            let i = infos.iter().position(|(info, _)| info.name == name).expect("a subcommand per sorter");
            let (info, leaves) = &infos[i];
            let params = parameters(info, leaves, sub)?;
            if sub.get_flag("show_config") {
                let mut merged = info.defaults.clone();
                merge(&mut merged, &params);
                println!("{}", serde_json::to_string_pretty(&merged)?);
                return Ok(());
            }
            let recording = RecordingArgs::from_arg_matches(sub)?;
            let output = OutputArgs::from_arg_matches(sub)?;
            let target = match m.get_one::<String>("runtime") {
                Some(r) => ComputeTarget::parse(r)?.checked()?,
                None => ComputeTarget::from_env()?,
            };
            let opened = recording.open()?;
            let rec = opened.source.info();
            println!(
                "{} on {} channels × {:.1} s, {}",
                info.title,
                rec.channel_count(),
                rec.duration_sec(),
                target.name()
            );
            let client = target.client()?;
            let t = Instant::now();
            let sorting = program.sorters[i].run(
                &client,
                opened.source.as_ref(),
                &opened.probe,
                &params,
                &RunProgress::new(json),
            )?;
            let seconds = t.elapsed().as_secs_f64();
            println!("{} units, {} spikes in {seconds:.1} s", sorting.num_units(), sorting.total_spikes());
            output.save(&sorting)?;
            done_line(json, sorting.num_units(), sorting.total_spikes(), seconds, &output.output);
            Ok(())
        }
        None => unreachable!("a subcommand is required"),
    }
}

/// `over`'s fields written over `base` (objects merged, everything else replaced).
fn merge(base: &mut Value, over: &Value) {
    match (base, over) {
        (Value::Object(b), Value::Object(o)) => {
            for (k, v) in o {
                merge(b.entry(k.clone()).or_insert(Value::Null), v);
            }
        }
        (b, o) => *b = o.clone(),
    }
}
