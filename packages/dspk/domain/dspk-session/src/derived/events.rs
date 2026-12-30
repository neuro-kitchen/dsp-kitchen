//! Event sets of a recording: the groups `events/<name>` of `<recording>.dspk.zarr`
//! ([`super`]), in the layout a `crossings` pipeline writes to a `.zarr` path
//! (`dspk_pipeline::write_events_zarr`: arrays `channel`, `onset_sample`, `offset_sample`,
//! `peak_sample`, `peak_value`; the sample rate and channel names as attributes). The app reads
//! the events in seconds, to draw them and align to them.

use std::path::{Path, PathBuf};

use dspk_ops::base::{DspError, DspResult};

pub use crate::derived_names::Event;

/// The event sets saved beside `recording`, by name.
pub fn tables(recording: &Path) -> Vec<PathBuf> {
    let mut tables: Vec<PathBuf> = std::fs::read_dir(super::events_dir(recording))
        .map(|dir| dir.filter_map(Result::ok).map(|e| e.path()).filter(|p| p.join("zarr.json").exists()).collect())
        .unwrap_or_default();
    tables.sort();
    tables
}

/// The events of the group at `dir`, by onset.
pub fn read(dir: &Path) -> DspResult<Vec<Event>> {
    let (events, rate, _) = dspk_pipeline::read_events_zarr(dir).map_err(|e| DspError::Io(e.to_string()))?;
    let secs = |s: u64| s as f64 / rate;
    let mut out: Vec<Event> = events
        .iter()
        .map(|e| Event {
            channel: e.channel as u32,
            onset_s: secs(e.onset),
            offset_s: e.offset.map(secs),
            peak_value: e.peak_value,
        })
        .collect();
    out.sort_by(|a, b| a.onset_s.total_cmp(&b.onset_s));
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn events_are_read_in_seconds_by_onset() {
        let dir = std::env::temp_dir().join(format!("dspk_events_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let rec = dir.join("rec.bin");
        let row = |channel, onset, offset, peak_value| dspk_ops::crossings::CrossingEvent {
            channel,
            onset,
            offset,
            peak_sample: onset,
            peak_value,
        };
        let rows = [row(1, 500, Some(750), 3.0), row(0, 250, None, -2.0)];
        let names = ["a".to_string(), "b".to_string()];
        super::super::ensure(&rec, &["/events"]).unwrap();
        let group = super::super::events_group(&rec, "biceps onsets");
        assert_eq!(group, dir.join("rec.dspk.zarr/events/biceps_onsets"));
        dspk_pipeline::write_events_zarr(&group, &rows, &names, 1000.0).unwrap();
        let event = |channel, onset_s, offset_s, peak_value| Event { channel, onset_s, offset_s, peak_value };
        let expected = vec![event(0, 0.25, None, -2.0), event(1, 0.5, Some(0.75), 3.0)];
        assert_eq!(read(&group).unwrap(), expected);
        // A second set beside it shares the store
        let second = super::super::events_group(&rec, "triceps");
        dspk_pipeline::write_events_zarr(&second, &rows[..1], &names, 1000.0).unwrap();
        assert_eq!(read(&group).unwrap().len(), 2);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
