//! How runs are named and where they go: `results/<recording>.<sorter>.<part>.<stamp>.sorting.zarr`
//! in the recording's project; which runs are of the same part; when each was made.

use std::path::{Path, PathBuf};

/// The project of `recording` (dsp-kitchen's folder in it: `.dspk/`).
pub fn project(recording: &Path) -> kitchen_services::project::ProjectLayout {
    kitchen_services::project::ProjectLayout::of_data(recording, "dspk")
}

/// `rec.bin` sorted by `sorter` over `start`…`start + duration` s → `rec.<sorter>.<start>-<end>s.sorting.zarr`
/// (the whole recording: `rec.<sorter>.sorting.zarr`).
fn run_name(recording: &Path, sorter: &str, start_sec: Option<f64>, duration_sec: Option<f64>) -> String {
    match (start_sec, duration_sec) {
        (None, None) => sorting_name(recording, sorter),
        (s, d) => {
            let s = s.unwrap_or(0.0);
            let end = d.map_or_else(|| "end".to_string(), |d| format!("{}", trim(s + d)));
            sorting_name(recording, &format!("{sorter}.{}-{end}s", trim(s)))
        }
    }
}

/// A run of `recording` in its project's `results/` ([`run_name`]).
pub fn run_path(recording: &Path, sorter: &str, start_sec: Option<f64>, duration_sec: Option<f64>) -> PathBuf {
    project(recording).result(&run_name(recording, sorter, start_sec, duration_sec))
}

/// A run on a server, beside the server's recording (the server keeps its own folders).
pub fn remote_run_path(recording: &Path, sorter: &str, start_sec: Option<f64>, duration_sec: Option<f64>) -> PathBuf {
    recording.with_file_name(run_name(recording, sorter, start_sec, duration_sec))
}

fn trim(v: f64) -> String {
    let t = format!("{v:.3}");
    t.trim_end_matches('0').trim_end_matches('.').to_string()
}

/// `run` (as [`run_path`] names it) with the time it starts in its name, UTC to the minute:
/// `rec.kilosort4.0-20s.20261117-2032.sorting.zarr`, so runs of the same part never collide and
/// say when they were made.
pub fn stamped(run: &Path, unix_secs: u64) -> PathBuf {
    let t = dspk_ops::base::time::wall::rfc3339_utc(unix_secs); // 2026-11-17T20:32:03Z
    let stamp = format!("{}{}{}-{}{}", &t[0..4], &t[5..7], &t[8..10], &t[11..13], &t[14..16]);
    let name = run.file_name().map_or_else(String::new, |n| n.to_string_lossy().into_owned());
    let stem = name.strip_suffix(".sorting.zarr").unwrap_or(&name);
    run.with_file_name(format!("{stem}.{stamp}.sorting.zarr"))
}

/// Whether `other` is a run of the same sorter over the same part as `run` (unstamped, as
/// [`run_path`] names it), by name: `other` is `run`, or `run` with a stamp, or with a `-2`…
/// (the folder is not compared: a server's runs are named by their path on it)
pub fn same_run(run: &Path, other: &Path) -> bool {
    let name = |p: &Path| p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let (base, other) = (name(run), name(other));
    let Some(stem) = base.strip_suffix(".sorting.zarr") else { return false };
    let Some(rest) = other.strip_suffix(".sorting.zarr").and_then(|o| o.strip_prefix(stem)) else { return false };
    rest.is_empty()
        || stamp_of(rest).is_some()
        || rest.strip_prefix('-').is_some_and(|n| !n.is_empty() && n.chars().all(|c| c.is_ascii_digit()))
}

/// `.20261117-2032` → its date and time as people read it (`17 Nov 2026, 20:32 UTC`).
fn stamp_of(rest: &str) -> Option<String> {
    let s = rest.strip_prefix('.')?;
    let (date, time) = s.split_once('-')?;
    if date.len() != 8 || time.len() != 4 || !date.chars().chain(time.chars()).all(|c| c.is_ascii_digit()) {
        return None;
    }
    const MONTHS: [&str; 12] = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
    let month = MONTHS.get(date[4..6].parse::<usize>().ok()?.checked_sub(1)?)?;
    Some(format!("{} {month} {}, {}:{} UTC", date[6..8].trim_start_matches('0'), &date[0..4], &time[0..2], &time[2..4]))
}

/// When run `other` (of the same part as `run`) was made, from the stamp in its name.
pub fn run_time(run: &Path, other: &Path) -> Option<String> {
    let name = |p: &Path| p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let stem = name(run).strip_suffix(".sorting.zarr")?.to_string();
    let other = name(other);
    stamp_of(other.strip_suffix(".sorting.zarr")?.strip_prefix(&stem)?)
}

/// `rec.bin` → `rec.<sorter>.sorting.zarr`.
fn sorting_name(recording: &Path, sorter: &str) -> String {
    format!("{}.{sorter}.sorting.zarr", stem_of(recording))
}

/// What the runs of `recording` are named after: `rec.nwb.zarr` → `rec`.
pub fn stem_of(recording: &Path) -> String {
    let name = recording.file_name().map_or_else(|| "recording".into(), |n| n.to_string_lossy().into_owned());
    name.trim_end_matches(".zarr").trim_end_matches(".bin").trim_end_matches(".cbin").trim_end_matches(".nwb").into()
}

/// The latest earlier run named as `base`: one of `listed` (the runs an interface knows), or a
/// folder beside `base` or beside the recording.
pub fn earlier_run(listed: Vec<PathBuf>, recording: &Path, base: &Path) -> Option<PathBuf> {
    #[cfg_attr(target_family = "wasm", allow(unused_mut))]
    let mut earlier: Vec<PathBuf> = listed.into_iter().filter(|r| same_run(base, r)).collect();
    #[cfg(target_family = "wasm")]
    let _ = recording;
    #[cfg(not(target_family = "wasm"))]
    for dir in [base.parent().map(PathBuf::from), recording.parent().map(PathBuf::from)]
        .into_iter()
        .flatten()
        .filter(|d| d.is_dir())
    {
        let on_disk: Vec<PathBuf> = std::fs::read_dir(&dir)
            .into_iter()
            .flatten()
            .flatten()
            .map(|e| e.path())
            .filter(|p| same_run(base, p) && !earlier.contains(p))
            .collect();
        earlier.extend(on_disk);
    }
    earlier.into_iter().max_by_key(|p| run_time(base, p).is_some())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_run_is_named_after_its_part() {
        assert_eq!(
            run_path(Path::new("/d/rec.bin"), "kilosort4", Some(10.0), Some(60.0)),
            PathBuf::from("/d/results/rec.kilosort4.10-70s.sorting.zarr")
        );
        assert_eq!(
            run_path(Path::new("/d/rec.bin"), "kilosort4", None, None),
            PathBuf::from("/d/results/rec.kilosort4.sorting.zarr")
        );
    }

    #[test]
    fn a_run_goes_to_results_or_beside_the_servers_recording() {
        assert_eq!(
            remote_run_path(Path::new("/srv/rec.bin"), "kilosort4", None, None),
            PathBuf::from("/srv/rec.kilosort4.sorting.zarr")
        );
        assert_eq!(
            run_path(Path::new("/d/results/rec.v2.processed.zarr"), "mountainsort5", None, None),
            PathBuf::from("/d/results/rec.v2.processed.mountainsort5.sorting.zarr")
        );
    }

    /// A run's name carries when it started; runs of the same part are recognised, stamped or
    /// not, and say when they were made.
    #[test]
    fn runs_are_stamped_and_recognised() {
        let run = run_path(Path::new("/d/rec.bin"), "kilosort4", None, Some(20.0));
        assert_eq!(run, PathBuf::from("/d/results/rec.kilosort4.0-20s.sorting.zarr"));
        let stamped = stamped(&run, 1_794_947_555); // 2026-11-17T20:32:35Z
        assert_eq!(stamped, PathBuf::from("/d/results/rec.kilosort4.0-20s.20261117-2032.sorting.zarr"));
        assert!(
            same_run(&run, &stamped)
                && same_run(&run, &run)
                && same_run(&run, Path::new("/d/rec.kilosort4.0-20s-2.sorting.zarr"))
        );
        assert!(!same_run(&run, Path::new("/d/rec.kilosort4.0-200s.sorting.zarr")), "another part");
        assert!(!same_run(&run, Path::new("/d/rec.mountainsort5.0-20s.sorting.zarr")));
        assert_eq!(run_time(&run, &stamped).as_deref(), Some("17 Nov 2026, 20:32 UTC"));
        assert_eq!(run_time(&run, &run), None);
    }
}
