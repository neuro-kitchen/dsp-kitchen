//! Sorting from the app: a request ([`SortRequest`]) run as one of the app's jobs. Everything else
//! about the sorter programs is [`dspk_electrophysiology::sorting`]'s.

use std::sync::atomic::Ordering;

use dspk_app_api::data::jobs::{Cancel, JobMessage};
use dspk_electrophysiology::sorting::progress::clean;
use dspk_electrophysiology::sorting::{LaunchError, Launcher, SortEvent, SortRequest, launch, programs};

/// Runs `request` on its own thread, reporting its progress and log to the job.
pub fn sort(request: SortRequest, send: impl Fn(JobMessage) + Send + Sync + 'static) -> Cancel {
    let cancel = Cancel::default();
    let Some(program) = programs::locate(&request.sorter) else {
        send(JobMessage::Failed(format!(
            "the program of {} not found: Install sorters below (or `dspk sorters install`)",
            request.sorter
        )));
        return cancel;
    };
    let launcher = Launcher::new(program);
    let stop = cancel.flag();
    std::thread::spawn(move || {
        // The stage last announced
        let mut stage = 0;
        let mut on_event = |event: SortEvent| match event {
            SortEvent::Progress(p) => {
                if p.step > 0 && p.step != stage {
                    stage = p.step;
                    send(JobMessage::Stage { step: p.step as usize, steps: p.steps as usize, name: p.stage.clone() });
                }
                send(JobMessage::Progress(p.text(), p.fraction()));
            }
            SortEvent::Error(message) => send(JobMessage::Log(message)),
            SortEvent::Log(line) => clean(&line).for_each(|l| send(JobMessage::Log(l))),
            SortEvent::Done(_) => {}
        };
        let ended = launch(&launcher, &request, &mut on_event, &stop);
        send(match ended {
            _ if stop.load(Ordering::Relaxed) => JobMessage::Failed("Cancelled".into()),
            Ok(ended) => match ended.by_status() {
                Ok(()) => JobMessage::Done(request.output),
                Err(why) => JobMessage::Failed(why),
            },
            Err(LaunchError::Start(e)) => {
                JobMessage::Failed(format!("Could not start {}: {e}", launcher.program.display()))
            }
            Err(LaunchError::Wait(e)) => JobMessage::Failed(format!("Failed: {e}")),
            Err(LaunchError::Cancelled) => JobMessage::Failed("Cancelled".into()),
        });
    });
    cancel
}
