//! A small sorting on disk, and the recording it could be of, for the tests of the document and of
//! its calls.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use dspk_ops::base::{MemoryRecording, RecordingSource};
use dspk_synapse::io::sorting::save_sorting_zarr;
use dspk_synapse::types::{SortedUnit, SortingOutput, WaveformTemplate};
use kitchen_client::Caller;
use serde_json::Value;

pub const RATE: f64 = 30_000.0;
/// One second.
pub const SAMPLES: usize = 30_000;

/// A folder of a test, removed after it.
pub struct Folder(pub PathBuf);

impl Folder {
    /// The sorting of the test `name`, just sorted.
    pub fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("dspk_document_{name}_{}.sorting.zarr", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        write_sorting(&dir, 0);
        Self(dir)
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// The spike times of the units: 0 and 1 on channel 0, 2 on channel 1.
pub fn times(unit: usize) -> Vec<u64> {
    let (spikes, after) = [(8, 0), (6, 400), (5, 700)][unit];
    (1..=spikes).map(|k| k * 1000 + after).collect()
}

/// Writes the sorting: units 0, 1 and 2, and `more` units like the last. Every other spike of a
/// unit is large.
pub fn write_sorting(dir: &Path, more: usize) {
    let unit = |id: usize| {
        let times = times(id.min(2));
        let channel = usize::from(id >= 2);
        let amplitudes = (0..times.len()).map(|k| if k % 2 == 0 { 50.0 } else { 90.0 }).collect();
        // 20 samples of 2 channels, the trough 5 samples in
        let mut mean = vec![0.0f32; 40];
        mean[channel * 20 + 5] = -10.0 - id as f32;
        let template = WaveformTemplate::new(vec![0, 1], 20, mean, vec![0.0; 40]);
        let places = vec![[0.0; 3]; times.len()];
        SortedUnit::from_spikes(id, channel, times, amplitudes, places, Some(template), RATE, SAMPLES as u64, 1.0)
    };
    let units = (0..3 + more).map(unit).collect();
    save_sorting_zarr(&SortingOutput::new("test", RATE, SAMPLES as u64, None, units, None), dir).unwrap();
}

/// Two channels, a sample up or down at each spike: down at the large ones.
pub fn recording() -> Arc<dyn RecordingSource> {
    let mut data = vec![0.0f32; 2 * SAMPLES];
    for unit in 0..3 {
        for (k, t) in times(unit).into_iter().enumerate() {
            let at = usize::from(unit == 2) * SAMPLES + t as usize;
            data[at] = if k % 2 == 0 { 5.0 } else { -5.0 };
            // A second difference between the spikes, so that they have two components
            data[at + 1] = (k % 3) as f32;
        }
    }
    Arc::new(MemoryRecording::new("test", data, 2, RATE).unwrap())
}

pub fn ana() -> Caller {
    Caller::new("Ana", "desktop")
}

pub fn agent() -> Caller {
    Caller::new("Ben", "agent")
}

/// JSON text as edits, one or a list.
pub fn edits(json: &str) -> Vec<Value> {
    match serde_json::from_str(json).unwrap() {
        Value::Array(edits) => edits,
        edit => vec![edit],
    }
}
