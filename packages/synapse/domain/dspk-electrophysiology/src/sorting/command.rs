//! The command line of a sorter program (the protocol is dspk-sorter-cli's `program`):
//! `<program> [--progress json] [--runtime R] [--verbose] <sorter> <recording> -o <output> …`.

use std::ffi::OsString;
use std::path::PathBuf;
use std::process::Command;

use super::request::SortRequest;

/// How this computer runs a sorter program. It belongs to who runs it, never to a request: a
/// client does not choose what a server executes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Launcher {
    /// The program to run.
    pub program: PathBuf,
    /// The compute runtime (`--runtime`); none: the program's default.
    pub runtime: Option<String>,
    /// Debug logs (`--verbose`).
    pub verbose: bool,
    /// How the output is named: `-o` (the app) or `--output` (a server); the same to the program.
    pub output_flag: &'static str,
}

impl Launcher {
    /// `program` as the app runs it: its default runtime, no debug logs, `-o`.
    pub fn new(program: impl Into<PathBuf>) -> Self {
        Self { program: program.into(), runtime: None, verbose: false, output_flag: "-o" }
    }

    fn options(&self, command: &mut Command) {
        if let Some(r) = &self.runtime {
            command.arg("--runtime").arg(r);
        }
        if self.verbose {
            command.arg("--verbose");
        }
    }

    /// The command that runs `request`, with progress as JSON lines. Each value is one argument,
    /// never through a shell.
    pub fn command(&self, request: &SortRequest) -> Command {
        let mut command = Command::new(&self.program);
        command.arg("--progress").arg("json");
        self.options(&mut command);
        let (recording, source) = request.reads();
        command.arg(&request.sorter).arg(recording).arg(self.output_flag).arg(&request.output);
        if let Some(s) = source {
            command.arg("--source").arg(s);
        }
        if let Some(p) = &request.probe {
            command.arg("--probe").arg(p);
        }
        if let Some(t) = request.start_sec {
            command.arg("--start-sec").arg(t.to_string());
        }
        if let Some(d) = request.duration_sec {
            command.arg("--duration-sec").arg(d.to_string());
        }
        for p in &request.parameters {
            command.arg(format!("--{}", p.flag)).arg(&p.value);
        }
        command
    }

    /// The command with the sorter and its arguments as typed (`dspk sort`): the program checks
    /// them, and draws its own progress.
    pub fn command_as_typed(&self, args: &[OsString]) -> Command {
        let mut command = Command::new(&self.program);
        self.options(&mut command);
        command.args(args);
        command
    }
}

#[cfg(test)]
mod tests {
    use super::super::request::{Parameter, SortInput};
    use super::*;

    fn line(command: &Command) -> String {
        let args: Vec<_> = command.get_args().map(|a| a.to_string_lossy()).collect();
        args.join(" ")
    }

    fn request() -> SortRequest {
        SortRequest {
            sorter: "kilosort4".into(),
            recording: "/d/rec.bin".into(),
            source: None,
            input: SortInput::Raw,
            start_sec: None,
            duration_sec: None,
            probe: None,
            parameters: Vec::new(),
            output: "/d/out.sorting.zarr".into(),
        }
    }

    /// The command lines the app wrote before this module.
    #[test]
    fn the_apps_command_lines() {
        let app = Launcher::new("/p/dspk-sort-kilosort");
        let whole = request();
        assert_eq!(app.command(&whole).get_program(), "/p/dspk-sort-kilosort");
        assert_eq!(line(&app.command(&whole)), "--progress json kilosort4 /d/rec.bin -o /d/out.sorting.zarr");
        let part = SortRequest {
            source: Some("imec0.ap".into()),
            start_sec: Some(10.0),
            duration_sec: Some(60.5),
            probe: Some("neuropixels1".into()),
            parameters: vec![Parameter::new("--th-learned", "8"), Parameter::new("--bad-channels", "1,2")],
            ..request()
        };
        assert_eq!(
            line(&app.command(&part)),
            "--progress json kilosort4 /d/rec.bin -o /d/out.sorting.zarr --source imec0.ap --probe neuropixels1 \
             --start-sec 10 --duration-sec 60.5 --th-learned 8 --bad-channels 1,2"
        );
        // A processed copy is read whole: the recording's source is not in it
        let processed = SortRequest { input: SortInput::Processed("/d/results/rec.v1.processed.zarr".into()), ..part };
        assert_eq!(
            line(&app.command(&processed)),
            "--progress json kilosort4 /d/results/rec.v1.processed.zarr -o /d/out.sorting.zarr --probe neuropixels1 \
             --start-sec 10 --duration-sec 60.5 --th-learned 8 --bad-channels 1,2"
        );
    }

    /// The command line `dspk serve` wrote before this module: its runtime, `--output`.
    #[test]
    fn a_servers_command_line() {
        let server = Launcher { runtime: Some("cuda".into()), output_flag: "--output", ..Launcher::new("p") };
        let request =
            SortRequest { duration_sec: Some(60.0), parameters: vec![Parameter::new("nblocks", "0")], ..request() };
        assert_eq!(
            line(&server.command(&request)),
            "--progress json --runtime cuda kilosort4 /d/rec.bin --output /d/out.sorting.zarr --duration-sec 60 \
             --nblocks 0"
        );
    }

    /// The command line `dspk sort` wrote before this module: the arguments as typed.
    #[test]
    fn a_typed_command_line() {
        let args: Vec<OsString> = ["kilosort4", "rec.bin", "-o", "x.sorting.zarr"].map(OsString::from).into();
        let plain = Launcher::new("p");
        assert_eq!(line(&plain.command_as_typed(&args)), "kilosort4 rec.bin -o x.sorting.zarr");
        let set = Launcher { runtime: Some("cpu".into()), verbose: true, ..plain };
        assert_eq!(line(&set.command_as_typed(&args)), "--runtime cpu --verbose kilosort4 rec.bin -o x.sorting.zarr");
    }
}
