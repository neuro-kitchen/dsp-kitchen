//! A run's name read back: `kilosort4.0-60s.20261208-1417-2` → the sorter (`kilosort4`), the
//! part (`0–60 s`), when it ran (the stamp is UTC; shown local, `Today 14:17`) and its repeat.
//! What [`crate::sort::run_path`] and [`crate::sort::stamped`] write.

/// The parts of a run's name.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct RunName {
    pub sorter: String,
    /// `0–60 s`, `30 s – end`; empty: the whole recording.
    pub part: String,
    /// When it ran (Unix seconds, UTC), from its stamp.
    pub unix: Option<i64>,
    /// A run named like an earlier one gets `-2`, `-3`…
    pub repeat: Option<u32>,
}

impl RunName {
    /// Reads `name` (the run without the recording's name and `.sorting.zarr`).
    pub fn parse(name: &str) -> Self {
        let mut out = RunName::default();
        let mut parts = name.split('.').peekable();
        out.sorter = parts.next().unwrap_or_default().to_string();
        // A sorter's own version (`kilosort4.0`)? Only when the next piece is not a part
        let rest: Vec<&str> = parts.collect();
        let mut sorter_more = Vec::new();
        for piece in rest {
            if let Some((unix, repeat)) = stamp(piece) {
                out.unix = Some(unix);
                out.repeat = repeat;
            } else if let Some(p) = part(piece) {
                // `kilosort4.0-60s`: `0-60s` is the part, not `kilosort4.0`
                out.part = p;
            } else if out.part.is_empty() && out.unix.is_none() {
                sorter_more.push(piece);
            }
        }
        if !sorter_more.is_empty() {
            out.sorter = std::iter::once(out.sorter.as_str()).chain(sorter_more).collect::<Vec<_>>().join(".");
        }
        out
    }

    /// `kilosort4 · 0–60 s` (the whole recording: `kilosort4 · whole`).
    pub fn title(&self) -> String {
        let part = if self.part.is_empty() { "whole" } else { &self.part };
        match self.repeat {
            Some(n) => format!("{} · {part} · #{n}", self.sorter),
            None => format!("{} · {part}", self.sorter),
        }
    }

    /// `Today 14:17` (none when the name has no stamp).
    pub fn when(&self) -> Option<String> {
        self.unix.map(kitchen_ui::when::when)
    }

    /// The title and when: what a picker shows.
    pub fn long(&self) -> String {
        match self.when() {
            Some(w) => format!("{} · {w}", self.title()),
            None => self.title(),
        }
    }
}

/// `0-60s` → `0–60 s`; `30-ends` → `30 s – end`.
fn part(piece: &str) -> Option<String> {
    let body = piece.strip_suffix('s')?;
    let (a, b) = body.split_once('-')?;
    a.parse::<f64>().ok()?;
    if b == "end" {
        return Some(format!("{a} s – end"));
    }
    b.parse::<f64>().ok()?;
    Some(format!("{a}–{b} s"))
}

/// `20261208-1417` or `20261208-1417-2` → (Unix seconds, repeat).
fn stamp(piece: &str) -> Option<(i64, Option<u32>)> {
    let mut it = piece.split('-');
    let (d, t) = (it.next()?, it.next()?);
    let repeat = match it.next() {
        Some(n) => Some(n.parse().ok()?),
        None => None,
    };
    if d.len() != 8 || t.len() != 4 || !d.bytes().chain(t.bytes()).all(|b| b.is_ascii_digit()) {
        return None;
    }
    let n = |s: &str| s.parse::<i64>().ok();
    let (y, m, day, h, min) = (n(&d[..4])?, n(&d[4..6])?, n(&d[6..])?, n(&t[..2])?, n(&t[2..])?);
    if !(1..=12).contains(&m) || !(1..=31).contains(&day) || h > 23 || min > 59 {
        return None;
    }
    Some((days_from_civil(y, m, day) * 86_400 + h * 3600 + min * 60, repeat))
}

/// Days since 1970-01-01 of a proleptic Gregorian date (Hinnant's algorithm).
fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let doy = (153 * (m + if m > 2 { -3 } else { 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_run_name_reads_back() {
        let r = RunName::parse("kilosort4.0-60s.20261208-1417");
        assert_eq!((r.sorter.as_str(), r.part.as_str()), ("kilosort4", "0–60 s"));
        assert_eq!(r.unix, Some(1_796_739_420)); // 2026-12-08 14:17 UTC
        assert_eq!(r.title(), "kilosort4 · 0–60 s");
        let r = RunName::parse("ms5.30-ends.20261208-1417-2");
        assert_eq!((r.part.as_str(), r.repeat), ("30 s – end", Some(2)));
        let r = RunName::parse("kilosort4");
        assert_eq!((r.title().as_str(), r.unix), ("kilosort4 · whole", None));
        assert_eq!(RunName::parse("kilosort4.0-10s").title(), "kilosort4 · 0–10 s");
    }
}
