//! How `serve` runs its clients' jobs: the sorter programs (separate processes, never linked; the
//! Kilosort one GPL-3.0), with progress as JSON lines on their stdout and their messages on stderr
//! as the job's log.

use std::path::PathBuf;
use std::sync::atomic::AtomicBool;

use dspk_electrophysiology::sorting::{LaunchError, Launcher, Parameter, SortEvent, SortInput, SortRequest, launch};
use dspk_stream::jobs::{JobProgress, JobReport, JobRunner, JobSpec};

/// Runs sorts with the sorter programs found (each with the sorters it runs), on `runtime`
/// (`serve --runtime`).
pub struct SorterRunner {
    pub programs: Vec<(&'static [&'static str], PathBuf)>,
    /// The compute runtime the sorts run on (`--runtime`); `None`: the sorter's default.
    pub runtime: Option<String>,
}

impl JobRunner for SorterRunner {
    fn sorters(&self) -> Vec<String> {
        self.programs.iter().flat_map(|(s, _)| s.iter().map(|s| s.to_string())).collect()
    }

    fn run(&self, job: &JobSpec, report: &dyn JobReport, cancel: &AtomicBool) -> Result<String, String> {
        let program = self
            .programs
            .iter()
            .find(|(s, _)| s.contains(&job.sorter.as_str()))
            .map(|(_, p)| p)
            .ok_or_else(|| format!("no sorter program for {} on this server", job.sorter))?;
        let launcher =
            Launcher { runtime: self.runtime.clone(), output_flag: "--output", ..Launcher::new(program.clone()) };
        // Names were checked by the server (plain flag names, none reserved)
        let request = SortRequest {
            sorter: job.sorter.clone(),
            recording: job.recording.clone(),
            source: job.source.clone(),
            input: SortInput::Raw,
            start_sec: job.start_sec,
            duration_sec: job.duration_sec,
            probe: job.probe.clone(),
            parameters: job.params.iter().map(|(name, value)| Parameter::new(name, value.clone())).collect(),
            output: job.output.clone(),
        };
        report.log(&format!("{} {} → {}", job.sorter, job.recording.display(), job.output.display()));
        let mut on_event = |event: SortEvent| match event {
            SortEvent::Progress(p) => report.progress(JobProgress {
                stage: p.stage,
                step: p.step,
                steps: p.steps,
                done: p.done,
                total: p.total,
                unit: p.unit,
            }),
            SortEvent::Done(done) => report.log(&done.summary()),
            SortEvent::Error(message) => report.log(&format!("error: {message}")),
            SortEvent::Log(line) => report.log(&line),
        };
        match launch(&launcher, &request, &mut on_event, cancel) {
            Ok(ended) => ended.by_answer(),
            Err(LaunchError::Start(e)) => Err(format!("starting {}: {e}", program.display())),
            Err(LaunchError::Cancelled) => Err("stopped".to_string()),
            Err(LaunchError::Wait(e)) => Err(e),
        }
    }
}
