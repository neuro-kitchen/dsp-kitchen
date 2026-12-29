//! Where a recording's derived data is and what it is made of: the names the desktop module
//! (`derived/`) and the browser's (`derived_web.rs`) share.

use std::path::{Path, PathBuf};

/// `rec.bin` → `rec.dspk.zarr` next to it (the recording's name without its data extension).
pub fn derived_store(recording: &Path) -> PathBuf {
    recording.with_file_name(format!("{}.dspk.zarr", stem(recording)))
}

/// The recording's file name without `.zarr`, `.nwb`, `.bin` or `.cbin` (and a trailing `/`).
pub fn stem(recording: &Path) -> String {
    let name = recording.file_name().map_or_else(|| "recording".into(), |n| n.to_string_lossy().into_owned());
    name.trim_end_matches('/')
        .trim_end_matches(".zarr")
        .trim_end_matches(".nwb")
        .trim_end_matches(".bin")
        .trim_end_matches(".cbin")
        .to_string()
}

/// The folder of the recording's event sets (the store's `events` group).
pub fn events_dir(recording: &Path) -> PathBuf {
    derived_store(recording).join("events")
}

/// Event set `name` of the recording (`name` made safe for a group name).
pub fn events_group(recording: &Path, name: &str) -> PathBuf {
    let safe: String =
        name.chars().map(|c| if c.is_alphanumeric() || matches!(c, '-' | '_' | '.') { c } else { '_' }).collect();
    events_dir(recording).join(if safe.is_empty() { "events".into() } else { safe })
}

/// Where a recording's epochs are kept.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Home {
    /// `<recording>.dspk.zarr` beside it.
    Derived,
    /// The recording's own `/intervals/epochs`: an NWB Zarr dspk made (never one the user
    /// brought). `start_sec`: the recording's start in seconds of the session.
    Nwb { start_sec: f64 },
}

/// One event, in seconds from the recording's start.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Event {
    pub channel: u32,
    pub onset_s: f64,
    /// `None`: the run ended inside the event.
    pub offset_s: Option<f64>,
    pub peak_value: f32,
}

/// The store's root attribute that holds the session metadata.
pub const ATTRIBUTE: &str = "nwb_session";

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paths_of_a_recording() {
        let rec = Path::new("/data/m1/rec.ap.bin");
        assert_eq!(derived_store(rec), Path::new("/data/m1/rec.ap.dspk.zarr"));
        assert_eq!(derived_store(Path::new("/data/x.zarr/")), Path::new("/data/x.dspk.zarr"));
        assert_eq!(events_group(rec, "biceps onsets"), Path::new("/data/m1/rec.ap.dspk.zarr/events/biceps_onsets"));
    }
}
