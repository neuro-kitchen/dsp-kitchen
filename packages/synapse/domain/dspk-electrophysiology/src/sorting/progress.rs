//! What a sorter program writes with `--progress json`: one JSON object per line on stdout
//! (`progress`, then `done` or `error`), read back as plain data. Every other line is its log.

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// How far a run is.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SortProgress {
    /// The stage's name (`Finding clips`).
    pub stage: String,
    /// Which stage it is, from 1.
    pub step: u32,
    /// How many stages the run has.
    pub steps: u32,
    /// How much of the stage is done, in `unit`s.
    pub done: u64,
    /// How much the stage has to do; 0: not known.
    pub total: u64,
    /// What is counted (`windows`).
    pub unit: String,
}

impl SortProgress {
    /// `[2/4] Finding clips 12/40 windows`.
    pub fn text(&self) -> String {
        let Self { stage, step, steps, done, total, unit } = self;
        if *total > 0 {
            format!("[{step}/{steps}] {stage} {done}/{total} {unit}")
        } else {
            format!("[{step}/{steps}] {stage}")
        }
    }

    /// The fraction of the whole run done: stages count equally.
    pub fn fraction(&self) -> Option<f32> {
        (self.steps > 0).then(|| {
            let within = if self.total > 0 { self.done.min(self.total) as f32 / self.total as f32 } else { 0.0 };
            (self.step.saturating_sub(1) as f32 + within) / self.steps as f32
        })
    }
}

/// What a run found, as its program says at the end.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SortDone {
    pub units: u64,
    pub spikes: u64,
    /// How long the sort took (s).
    pub seconds: f64,
}

impl SortDone {
    /// `120 units, 45000 spikes in 63.2 s`.
    pub fn summary(&self) -> String {
        format!("{} units, {} spikes in {:.1} s", self.units, self.spikes, self.seconds)
    }
}

/// What a running sorter program says.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SortEvent {
    Progress(SortProgress),
    /// The sorting is written.
    Done(SortDone),
    /// Why it failed.
    Error(String),
    /// A line of its log, as written.
    Log(String),
}

/// The event of one stdout line; none: a line of the log.
pub fn read_line(line: &str) -> Option<SortEvent> {
    let v: Value = serde_json::from_str(line).ok()?;
    let text = |k: &str| v.get(k).and_then(Value::as_str).unwrap_or_default().to_string();
    let num = |k: &str| v.get(k).and_then(Value::as_u64).unwrap_or(0);
    match v.get("event")?.as_str()? {
        "progress" => Some(SortEvent::Progress(SortProgress {
            stage: text("stage"),
            step: num("step") as u32,
            steps: num("steps") as u32,
            done: num("done"),
            total: num("total"),
            unit: text("unit"),
        })),
        "done" => Some(SortEvent::Done(SortDone {
            units: num("units"),
            spikes: num("spikes"),
            seconds: v.get("seconds").and_then(Value::as_f64).unwrap_or(0.0),
        })),
        "error" => Some(SortEvent::Error(text("message"))),
        _ => None,
    }
}

/// A log line as people read it: a bar redrawn with `\r` split, colour codes and blanks removed.
pub fn clean(line: &str) -> impl Iterator<Item = String> + '_ {
    line.split('\r').map(|piece| strip_ansi(piece.trim())).filter(|l| !l.is_empty())
}

/// Removes terminal colour codes (`ESC [ … m`) from a progress line.
pub fn strip_ansi(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c == '\u{1b}' {
            for d in chars.by_ref() {
                if d.is_ascii_alphabetic() {
                    break;
                }
            }
        } else {
            out.push(c);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn progress_lines_are_read() {
        assert_eq!(strip_ansi("\u{1b}[32mdone\u{1b}[0m 3 units"), "done 3 units");
        assert_eq!(clean("a 1\r\u{1b}[1ma 2\u{1b}[0m\r").collect::<Vec<_>>(), ["a 1", "a 2"]);
        let line =
            r#"{"event":"progress","stage":"Finding clips","step":2,"steps":4,"done":10,"total":40,"unit":"windows"}"#;
        let Some(SortEvent::Progress(p)) = read_line(line) else { panic!("a progress line") };
        assert_eq!((p.step, p.steps, p.stage.as_str()), (2, 4, "Finding clips"));
        assert_eq!((p.text().as_str(), p.fraction()), ("[2/4] Finding clips 10/40 windows", Some(0.3125)));
        assert_eq!(read_line(r#"{"event":"error","message":"no probe"}"#), Some(SortEvent::Error("no probe".into())));
        let Some(SortEvent::Done(d)) = read_line(r#"{"event":"done","units":3,"spikes":40,"seconds":1.52}"#) else {
            panic!("a done line")
        };
        assert_eq!(d.summary(), "3 units, 40 spikes in 1.5 s");
        assert_eq!(read_line("plain text"), None);
        assert_eq!(read_line("12"), None);
    }
}
