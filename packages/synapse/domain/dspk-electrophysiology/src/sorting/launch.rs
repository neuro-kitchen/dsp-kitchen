//! Runs a sorter program to its end (blocking: call it off the UI thread), its lines given as
//! [`SortEvent`]s on the calling thread. Setting `cancel` stops the program.

use std::collections::VecDeque;
use std::io::{BufRead as _, BufReader, Read};
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::time::Duration;

use super::command::Launcher;
use super::progress::{SortDone, SortEvent, clean, read_line};
use super::request::SortRequest;

/// How often a running sort checks whether it was asked to stop.
const POLL: Duration = Duration::from_millis(200);
/// How often a program that closed its output is looked at until it ends.
const ENDING: Duration = Duration::from_millis(10);
/// The lines of stderr kept to say why a run failed.
const TAIL_LINES: usize = 40;

/// Why a run has no end to read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LaunchError {
    /// The program did not start.
    Start(String),
    /// It was asked to stop, and stopped.
    Cancelled,
    /// Its end could not be waited for.
    Wait(String),
}

/// How a sorter program ended. The app goes by its exit status ([`Self::by_status`]), a server by
/// what the program answered ([`Self::by_answer`]).
#[derive(Debug, Clone, PartialEq)]
pub struct Ended {
    /// Whether it ended with exit status 0.
    pub success: bool,
    /// The exit status as text (`exit status: 1`).
    pub status: String,
    /// What it answered: the sorting it wrote, or why it failed.
    pub answer: Option<Result<SortDone, String>>,
    /// The last thing it said (its error, or a line of its log).
    pub last: String,
    /// The last lines of its stderr.
    pub stderr: Vec<String>,
}

impl Ended {
    /// `Err`: the exit status and the last thing the program said.
    pub fn by_status(&self) -> Result<(), String> {
        if self.success { Ok(()) } else { Err(format!("Failed ({}): {}", self.status, self.last)) }
    }

    /// `Ok`: a one-line summary; `Err`: the program's own error, else why it ended without one.
    pub fn by_answer(&self) -> Result<String, String> {
        match &self.answer {
            Some(Ok(done)) => Ok(done.summary()),
            Some(Err(message)) => Err(message.clone()),
            None if self.success => Ok("done".into()),
            None => Err(why_failed(&self.status, &self.stderr)),
        }
    }
}

/// Which pipe a line came from.
#[derive(Clone, Copy, PartialEq)]
enum Pipe {
    Out,
    Err,
}

/// Runs `request` with `launcher`'s program until it ends, or until `cancel` is set (the program
/// is then killed).
pub fn launch(
    launcher: &Launcher,
    request: &SortRequest,
    on_event: &mut dyn FnMut(SortEvent),
    cancel: &AtomicBool,
) -> Result<Ended, LaunchError> {
    let mut command = launcher.command(request);
    command.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = command.spawn().map_err(|e| LaunchError::Start(e.to_string()))?;
    let (stdout, stderr) = (child.stdout.take().expect("piped"), child.stderr.take().expect("piped"));
    let (tx, rx) = mpsc::channel::<(Pipe, String)>();
    let tx_err = tx.clone();
    let (mut answer, mut last, mut tail) = (None, String::new(), VecDeque::<String>::new());

    std::thread::scope(|scope| {
        scope.spawn(move || read_lines(stdout, |l| tx.send((Pipe::Out, l)).is_ok()));
        scope.spawn(move || read_lines(stderr, |l| tx_err.send((Pipe::Err, l)).is_ok()));
        let mut open = true;
        let status = loop {
            if cancel.load(Ordering::Relaxed) {
                let _ = child.kill();
                let _ = child.wait();
                return Err(LaunchError::Cancelled);
            }
            if !open {
                match child.try_wait() {
                    Ok(Some(status)) => break status,
                    Ok(None) => std::thread::sleep(ENDING),
                    Err(e) => return Err(LaunchError::Wait(e.to_string())),
                }
                continue;
            }
            let (pipe, line) = match rx.recv_timeout(POLL) {
                Ok(l) => l,
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                // The program closed its output: it is ending
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    open = false;
                    continue;
                }
            };
            let event = match pipe {
                Pipe::Out => read_line(&line),
                Pipe::Err => {
                    if tail.len() >= TAIL_LINES {
                        tail.pop_front();
                    }
                    tail.push_back(line.clone());
                    None
                }
            };
            let event = event.unwrap_or(SortEvent::Log(line));
            match &event {
                SortEvent::Done(done) => answer = Some(Ok(done.clone())),
                SortEvent::Error(message) => {
                    answer = Some(Err(message.clone()));
                    last = message.clone();
                }
                SortEvent::Log(line) => {
                    if let Some(l) = clean(line).last() {
                        last = l;
                    }
                }
                SortEvent::Progress(_) => {}
            }
            on_event(event);
        };
        Ok(Ended { success: status.success(), status: status.to_string(), answer, last, stderr: tail.into() })
    })
}

/// Gives each line of `pipe` to `line` (bytes that are not UTF-8 replaced) until it closes or
/// `line` says stop.
fn read_lines(pipe: impl Read, line: impl Fn(String) -> bool) {
    let mut reader = BufReader::new(pipe);
    let mut buf = Vec::new();
    while reader.read_until(b'\n', &mut buf).is_ok_and(|n| n > 0) {
        if buf.last() == Some(&b'\n') {
            buf.pop();
            if buf.last() == Some(&b'\r') {
                buf.pop();
            }
        }
        if !line(String::from_utf8_lossy(&buf).into_owned()) {
            return;
        }
        buf.clear();
    }
}

/// Why the sorter program ended without an answer, from its last lines on stderr: the GPU's memory
/// said in words (another program holds it), else the panic's own line, else the exit status.
fn why_failed(status: &str, stderr: &[String]) -> String {
    if stderr.iter().any(|l| l.contains("Out of Memory") || l.contains("out of memory") || l.contains("OUT_OF_MEMORY"))
    {
        return "the GPU ran out of memory: another program holds it (nvidia-smi lists who); sort when it is free, or with a shorter part".into();
    }
    match stderr.iter().rev().find(|l| l.contains("panicked at") || l.starts_with("Error") || l.starts_with("error")) {
        Some(l) => format!("the sorter failed ({status}): {}", l.trim()),
        None => format!("the sorter exited with {status}"),
    }
}

#[cfg(all(test, unix))]
mod tests {
    use std::os::unix::fs::PermissionsExt as _;
    use std::path::{Path, PathBuf};
    use std::sync::Mutex;
    use std::time::Instant;

    use super::super::request::SortInput;
    use super::*;

    /// One fake sorter at a time: a program is refused ("text file busy") while another test's
    /// child still holds the file open for writing.
    static ONE: Mutex<()> = Mutex::new(());

    /// A sorter program that writes its arguments beside itself, then does as its sorter's name says.
    const FAKE: &str = r#"#!/bin/sh
printf '%s ' "$@" > "$0.args"
echo 'reading the recording'
echo '{"event":"progress","stage":"Reading","step":1,"steps":2,"done":5,"total":10,"unit":"windows"}'
case "$3" in
  slow) exec sleep 60 ;;
  broken) echo '{"event":"error","message":"no probe"}'; exit 3 ;;
  crash) echo 'thread main panicked at x.rs' >&2; exit 101 ;;
esac
echo '{"event":"done","units":3,"spikes":40,"seconds":1.5}'
"#;

    fn fake(name: &str) -> (PathBuf, Launcher) {
        let dir = std::env::temp_dir().join(format!("dspk-fake-sorter-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let program = dir.join("sorter");
        std::fs::write(&program, FAKE).unwrap();
        std::fs::set_permissions(&program, std::fs::Permissions::from_mode(0o755)).unwrap();
        (dir, Launcher::new(program))
    }

    fn request(sorter: &str, dir: &Path) -> SortRequest {
        SortRequest {
            sorter: sorter.into(),
            recording: "/d/rec.bin".into(),
            source: None,
            input: SortInput::Raw,
            start_sec: None,
            duration_sec: None,
            probe: None,
            parameters: Vec::new(),
            output: dir.join("out.sorting.zarr"),
        }
    }

    #[test]
    fn a_fake_sorter_reports_and_ends() {
        let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
        let (dir, launcher) = fake("ends");
        let go = AtomicBool::new(false);
        let mut events = Vec::new();
        let ended = launch(&launcher, &request("quick", &dir), &mut |e| events.push(e), &go).unwrap();
        assert!(matches!(&events[0], SortEvent::Log(l) if l == "reading the recording"));
        assert!(matches!(&events[1], SortEvent::Progress(p) if p.fraction() == Some(0.25)));
        assert!(matches!(&events[2], SortEvent::Done(d) if d.units == 3));
        assert_eq!(ended.by_status(), Ok(()));
        assert_eq!(ended.by_answer().unwrap(), "3 units, 40 spikes in 1.5 s");
        let args = std::fs::read_to_string(dir.join("sorter.args")).unwrap();
        assert!(args.starts_with("--progress json quick /d/rec.bin -o "), "{args}");

        let ended = launch(&launcher, &request("broken", &dir), &mut |_| {}, &go).unwrap();
        assert_eq!(ended.by_status().unwrap_err(), "Failed (exit status: 3): no probe");
        assert_eq!(ended.by_answer().unwrap_err(), "no probe");

        let ended = launch(&launcher, &request("crash", &dir), &mut |_| {}, &go).unwrap();
        assert_eq!(
            ended.by_answer().unwrap_err(),
            "the sorter failed (exit status: 101): thread main panicked at x.rs"
        );

        let none = launch(&Launcher::new(dir.join("none")), &request("quick", &dir), &mut |_| {}, &go);
        assert!(matches!(none, Err(LaunchError::Start(_))));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_cancelled_sorter_is_stopped() {
        let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
        let (dir, launcher) = fake("cancelled");
        let cancel = AtomicBool::new(false);
        let started = Instant::now();
        // Returning at all says the program is gone: its output is read until it closes
        let ended = launch(
            &launcher,
            &request("slow", &dir),
            &mut |e| {
                if matches!(e, SortEvent::Progress(_)) {
                    cancel.store(true, Ordering::Relaxed);
                }
            },
            &cancel,
        );
        assert_eq!(ended, Err(LaunchError::Cancelled));
        assert!(started.elapsed() < Duration::from_secs(30), "the program slept on");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
