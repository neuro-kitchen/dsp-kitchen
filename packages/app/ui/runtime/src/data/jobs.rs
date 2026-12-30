//! Long work started from the UI, on its own thread, with progress and cancel ([`JobMessage`],
//! [`Cancel`]): writing a view (its recording through its op chain, dspk-pipeline). Plugins run
//! theirs the same way (electrophysiology: sorting through the separate sorter programs).

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use dspk_pipeline::{OutputFormat, PipelineSpec};

use dspk_session::results::{branched, run_part};
pub use dspk_session::results::{branches_together, gives_events, processed_path, project_of};
#[cfg(not(target_family = "wasm"))]
pub use dspk_session::results::{record_result, record_result_in};
use dspk_session::session::{RecordingRef, ViewDoc};

/// A message from a running job.
#[derive(Debug, Clone)]
pub enum JobMessage {
    /// Progress line for the status bar (and the fraction done when known).
    Progress(String, Option<f32>),
    /// A program's stage `step` of `steps` (from 1) began, with its name (`--progress json`).
    Stage {
        step: usize,
        steps: usize,
        name: String,
    },
    /// A line the program wrote (its log; the job keeps the last ones for Show log).
    Log(String),
    /// Finished: the file written.
    Done(PathBuf),
    Failed(String),
}

/// Cancels a running job.
#[derive(Clone, Default)]
pub struct Cancel {
    flag: Arc<AtomicBool>,
    then: Arc<Mutex<Option<Stop>>>,
}

/// What stops work that does not look at the flag.
type Stop = Box<dyn FnOnce() + Send>;

impl Cancel {
    pub fn cancel(&self) {
        self.flag.store(true, Ordering::Relaxed);
        let stop = self.stop().take();
        if let Some(stop) = stop {
            stop();
        }
    }

    /// Runs `stop` once cancelled (now, when it is already): for work that is told to stop rather
    /// than looks at the flag (a core's run). It takes no time.
    pub fn then(&self, stop: impl FnOnce() + Send + 'static) {
        *self.stop() = Some(Box::new(stop));
        if self.cancelled() {
            self.cancel();
        }
    }

    fn stop(&self) -> MutexGuard<'_, Option<Stop>> {
        self.then.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn cancelled(&self) -> bool {
        self.flag.load(Ordering::Relaxed)
    }

    /// The flag [`Self::cancel`] sets, for work that checks it itself (neuro-io's writer, a sorter
    /// program's launch).
    pub fn flag(&self) -> Arc<AtomicBool> {
        self.flag.clone()
    }
}

/// The processed recording of `view` written to `output` (Zarr: compressed, parallel; float32).
///
/// A page served by `dspk serve` writes on its server (under its data root, the chain's scripts
/// sent along); a page on its own writes no files yet.
pub fn write_view(view: &ViewDoc, output: PathBuf, send: impl Fn(JobMessage) + Send + Sync + 'static) -> Cancel {
    let spec: PipelineSpec = view.pipeline(output.clone(), OutputFormat::Zarr);
    if crate::platform::remote::served() {
        return crate::platform::remote::write_on_server(spec, output, send);
    }
    if crate::platform::remote::runs_alone() {
        send(JobMessage::Failed("A page on its own writes no files yet: open it from dspk serve".into()));
        return Cancel::default();
    }
    let doing = format!("Writing {}", file_name(&output));
    run_spec(spec, view.recording.clone(), output, doing, "Write failed", send)
}

/// Runs `spec` on its own thread over the part of the recording `rec` names: progress as
/// `<doing> · 40 %`, then [`JobMessage::Done`] with `output`, or `<failed>: <why>`.
fn run_spec(
    spec: PipelineSpec,
    rec: RecordingRef,
    output: PathBuf,
    doing: String,
    failed: &'static str,
    send: impl Fn(JobMessage) + Send + 'static,
) -> Cancel {
    let cancel = Cancel::default();
    let c = cancel.clone();
    std::thread::spawn(move || {
        let base = output.parent().map(Path::to_path_buf).unwrap_or_default();
        let open = |p: &Path, source: Option<&str>| crate::sources::open(p, source);
        let result = run_part(spec, &rec, &base, open, |p| {
            let f = p.windows_done as f32 / p.windows.max(1) as f32;
            send(JobMessage::Progress(format!("{doing} · {:.0} %", f * 100.0), Some(f)));
            !c.cancelled()
        });
        send(match result {
            Ok(_) => JobMessage::Done(output),
            Err(e) => JobMessage::Failed(format!("{failed}: {e}")),
        });
    });
    cancel
}

/// The events of `view` (its chain ends with a `crossings` op) written as the Zarr group `output`
/// (inside the recording's `.dspk.zarr`).
pub fn write_events(view: &ViewDoc, output: PathBuf, send: impl Fn(JobMessage) + Send + 'static) -> Cancel {
    let spec: PipelineSpec = view.pipeline(output.clone(), OutputFormat::Events);
    run_spec(spec, view.recording.clone(), output, "Finding events".into(), "Events failed", send)
}

/// Writes several chains of one recording in one read of it ([`branched`]); `outputs[i]` is chain
/// `i`'s file. The chains go together ([`branches_together`]).
pub fn write_branches(
    chains: Vec<ViewDoc>,
    outputs: Vec<PathBuf>,
    send: impl Fn(JobMessage) + Send + 'static,
) -> Cancel {
    let Some(first) = chains.first() else {
        send(JobMessage::Failed("nothing to write".into()));
        return Cancel::default();
    };
    let doing = format!("Writing {} outputs in one read", outputs.len());
    run_spec(branched(&chains, &outputs), first.recording.clone(), outputs[0].clone(), doing, "Write failed", send)
}

pub fn file_name(p: &Path) -> String {
    p.file_name().map_or_else(|| p.display().to_string(), |n| n.to_string_lossy().into_owned())
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicUsize;

    use super::*;

    #[test]
    fn work_that_is_told_to_stop_is_told_once_also_when_cancelled_before() {
        let told = Arc::new(AtomicUsize::new(0));
        let tell = |cancel: &Cancel| {
            let told = told.clone();
            cancel.then(move || {
                told.fetch_add(1, Ordering::Relaxed);
            });
        };
        let cancel = Cancel::default();
        tell(&cancel);
        assert_eq!(told.load(Ordering::Relaxed), 0);
        cancel.clone().cancel();
        cancel.cancel();
        assert_eq!(told.load(Ordering::Relaxed), 1);
        tell(&cancel);
        assert_eq!((told.load(Ordering::Relaxed), cancel.cancelled()), (2, true));
    }
}
