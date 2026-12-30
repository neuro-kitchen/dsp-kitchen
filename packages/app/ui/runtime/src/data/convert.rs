//! A recording converted to NWB Zarr beside it, when the user says yes (plan 68), as a job
//! ([`dspk_session::convert`] does it; never forced, and the original is never touched).

use std::path::PathBuf;

pub use dspk_session::convert::{convertible, is_zarr, nwb_path};

use super::jobs::{Cancel, JobMessage, file_name};

/// Converts `recording` to NWB Zarr at `out` on a thread of its own: progress as it copies,
/// then `Done(out)`.
pub fn to_nwb_zarr(recording: PathBuf, out: PathBuf, send: impl Fn(JobMessage) + Send + Sync + 'static) -> Cancel {
    let cancel = Cancel::default();
    let flag = cancel.flag();
    std::thread::spawn(move || {
        let name = file_name(&out);
        let progress =
            |f: f32| send(JobMessage::Progress(format!("Converting to {name} · {:.0} %", f * 100.0), Some(f)));
        let converted = dspk_session::convert::to_nwb_zarr(&recording, &out, flag, &progress);
        send(match converted {
            Ok(()) => JobMessage::Done(out),
            Err(e) => JobMessage::Failed(format!("Conversion failed: {e}")),
        });
    });
    cancel
}

#[cfg(test)]
mod tests {
    use super::*;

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
