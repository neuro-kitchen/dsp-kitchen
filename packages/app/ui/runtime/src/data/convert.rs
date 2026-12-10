//! A recording converted to NWB Zarr beside it, when the user says yes (plan 68; never forced:
//! raw data is never touched). The converted store is the recording dspk works on from then on
//! (listed in `project.dspk.json` as kind `recording`, made from the original), read on Zarr's
//! fast path, and where what dspk derives can live in the standard's own form.
//!
//! The recording is read by neuro-io's reader for it (SpikeGLX `.bin`/`.cbin`, a raw `.bin` with
//! a JSON sidecar) and written by neuro-io's NWB writer: values kept as stored with their gain,
//! the session's start from the file's time when the recording does not say it.

use std::path::{Path, PathBuf};

use neuro_io::nwb::metadata_file::MetadataFile;
use neuro_io::nwb::{NwbOptions, plan, write};
use neuro_io::reader::Reader;

use super::jobs::{Cancel, JobMessage, file_name};

/// The readers dspk converts with.
fn readers() -> [&'static dyn Reader; 2] {
    [&neuro_io::spikeglx::SpikeGlx, &neuro_io::raw::Raw]
}

/// The reader that claims `recording` most surely.
fn reader_for(recording: &Path) -> Option<&'static dyn Reader> {
    readers()
        .into_iter()
        .filter_map(|r| r.detect(recording).map(|d| (r, d.confidence)))
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(r, _)| r)
}

/// A Zarr store (a folder with `zarr.json` or `.zgroup`, or named `.zarr`).
pub fn is_zarr(path: &Path) -> bool {
    path.extension().is_some_and(|e| e == "zarr")
        || (path.is_dir() && (path.join("zarr.json").is_file() || path.join(".zgroup").is_file()))
}

/// Whether dspk can convert `recording` to NWB Zarr: not Zarr already, and a reader claims it.
pub fn convertible(recording: &Path) -> bool {
    !is_zarr(recording) && reader_for(recording).is_some()
}

/// `rec.ap.bin` → `rec.ap.nwb.zarr` beside it.
pub fn nwb_path(recording: &Path) -> PathBuf {
    let stem = recording.file_stem().map_or_else(|| "recording".into(), |s| s.to_string_lossy().into_owned());
    recording.with_file_name(format!("{stem}.nwb.zarr"))
}

/// Converts `recording` to NWB Zarr at `out` on a thread of its own: progress as it copies,
/// then `Done(out)`. Written to `<out>.part` first and renamed, so a cancelled or failed
/// conversion never leaves a store that looks whole.
pub fn to_nwb_zarr(recording: PathBuf, out: PathBuf, send: impl Fn(JobMessage) + Send + Sync + 'static) -> Cancel {
    let cancel = Cancel::default();
    let flag = cancel.flag();
    std::thread::spawn(move || {
        let part = out.with_file_name(format!("{}.part", file_name(&out)));
        let _ = std::fs::remove_dir_all(&part);
        let result = (|| -> Result<PathBuf, String> {
            let reader = reader_for(&recording).ok_or("no reader for this recording")?;
            let mut session = reader.open(&recording, &Default::default()).map_err(|e| e.to_string())?;
            let mut meta = MetadataFile::template(&session);
            if meta.session.start_time.is_none() {
                let modified = std::fs::metadata(&recording).and_then(|m| m.modified()).ok();
                meta.session.start_time = Some(rfc3339(modified.unwrap_or(std::time::UNIX_EPOCH)));
            }
            if meta.session.description.is_none() {
                meta.session.description = Some(format!(
                    "{} ({}), converted by dspk {}",
                    file_name(&recording),
                    reader.name(),
                    env!("CARGO_PKG_VERSION")
                ));
            }
            let nwb = plan(&mut session, &meta, identifier);
            if nwb.has_errors() {
                let errors: Vec<&str> = nwb
                    .issues
                    .iter()
                    .filter(|i| i.level == neuro_io::issue::Level::Error)
                    .map(|i| i.message.as_str())
                    .collect();
                return Err(errors.join("; "));
            }
            let options = NwbOptions { cancel: Some(flag), ..Default::default() };
            let name = file_name(&out);
            write(&session, &nwb, &part, &options, &|p| {
                let f = p.done as f32 / p.total.max(1) as f32;
                send(JobMessage::Progress(format!("Converting to {name} · {:.0} %", f * 100.0), Some(f)));
            })
            .map_err(|e| e.to_string())?;
            std::fs::rename(&part, &out).map_err(|e| format!("{}: {e}", out.display()))?;
            Ok(out.clone())
        })();
        send(match result {
            Ok(path) => JobMessage::Done(path),
            Err(e) => {
                let _ = std::fs::remove_dir_all(&part);
                JobMessage::Failed(format!("Conversion failed: {e}"))
            }
        });
    });
    cancel
}

/// A new NWB file's identifier: unique enough without a UUID crate (time and process).
fn identifier() -> String {
    let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos());
    format!("dspk-{nanos:x}-{:x}", std::process::id())
}

/// RFC 3339 (UTC) of a file time, without a date crate (Howard Hinnant's civil date).
fn rfc3339(t: std::time::SystemTime) -> String {
    let s = t.duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs() as i64);
    let (days, rem) = (s.div_euclid(86_400), s.rem_euclid(86_400));
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!("{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z", rem / 3600, rem % 3600 / 60, rem % 60)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_recording_converts_beside_itself() {
        assert_eq!(nwb_path(Path::new("/d/rec.ap.bin")), Path::new("/d/rec.ap.nwb.zarr"));
        assert!(is_zarr(Path::new("/d/rec.nwb.zarr")));
        assert!(!convertible(Path::new("/d/rec.nwb.zarr")), "Zarr needs no conversion");
        assert_eq!(
            rfc3339(std::time::UNIX_EPOCH + std::time::Duration::from_secs(1_796_914_349)),
            "2026-12-10T14:52:29Z"
        );
    }

    #[test]
    fn a_raw_bin_converts_to_nwb_zarr_and_stays_as_it_was() {
        let dir = std::env::temp_dir().join(format!("dspk-convert-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let (channels, samples) = (4usize, 3000usize);
        let values: Vec<i16> = (0..channels * samples).map(|i| (i % 977) as i16 - 400).collect();
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let bin = dir.join("rec.bin");
        std::fs::write(&bin, &bytes).unwrap();
        std::fs::write(dir.join("rec.json"), r#"{"channels": 4, "sample_rate_hz": 30000, "gain_uv": 0.195}"#).unwrap();
        assert!(convertible(&bin));
        let out = nwb_path(&bin);
        let (tx, rx) = std::sync::mpsc::channel();
        let _cancel = to_nwb_zarr(bin.clone(), out.clone(), move |m| {
            let _ = tx.send(m);
        });
        let done = loop {
            match rx.recv_timeout(std::time::Duration::from_secs(60)).expect("the conversion ends") {
                JobMessage::Done(p) => break p,
                JobMessage::Failed(e) => panic!("{e}"),
                _ => {}
            }
        };
        assert_eq!(done, out);
        assert!(out.join("zarr.json").is_file() || out.join(".zgroup").is_file(), "a Zarr store");
        assert!(!dir.join("rec.nwb.zarr.part").exists(), "the part store is renamed");
        assert_eq!(std::fs::read(&bin).unwrap(), bytes, "the original is never written");
        assert!(!convertible(&out));
        // dspk opens the copy (by the formats the app registers), with the stored values
        let source = dspk_synapse::io::open(&out).expect("dspk opens the NWB Zarr copy");
        assert_eq!(source.info().channels.len(), channels);
        assert_eq!(source.info().samples, samples as u64);
        // The stored values with their gain: one scale for every sample (whatever the unit)
        let mut read = vec![0f32; 100];
        source.read(&[1], 0..100, &mut read).unwrap();
        let stored: Vec<f32> = (0..100).map(|t| f32::from(values[t * channels + 1])).collect();
        let scale = read[1] / stored[1];
        assert!(scale > 0.0, "{read:?}");
        for (r, v) in read.iter().zip(&stored) {
            assert!((r - v * scale).abs() <= 1e-3 * (v * scale).abs().max(1e-6), "{r} vs {v} × {scale}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
