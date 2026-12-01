//! NWB acquisition series (continuous data in an NWB-zarr store), read by neuro-io and served as
//! dspk sources: electrical series in µV, rates and start times exact.

use std::ops::Range;
use std::path::Path;
use std::sync::Arc;

use dspk::io::neuro::NeuroRecording;
use dspk_ops::base::{DspResult, RecordingInfo, RecordingSource};
pub use neuro_io::nwb::read::acquisition::{SeriesEntry, is_nwb_zarr, list_series, list_series_in};
use zarrs::storage::ReadableStorageTraits;

/// One acquisition series of an NWB-zarr store as a dspk source.
pub struct NwbZarrRecording(NeuroRecording);

impl NwbZarrRecording {
    fn adapt(rec: neuro_io::nwb::NwbZarrRecording) -> DspResult<Self> {
        Ok(Self(NeuroRecording::new(Arc::new(rec))?))
    }

    /// The store's main series (the first electrical series).
    pub fn open(path: &Path) -> DspResult<Self> {
        Self::adapt(neuro_io::nwb::NwbZarrRecording::open(path)?)
    }

    /// Series `series` (its path in the store, `acquisition/<name>`).
    pub fn open_series(path: &Path, series: &str) -> DspResult<Self> {
        Self::adapt(neuro_io::nwb::NwbZarrRecording::open_series(path, series)?)
    }

    /// The main series of an opened store (a browser's), named `label`.
    pub fn open_in(store: Arc<dyn ReadableStorageTraits>, label: &str, acquisition: &[String]) -> DspResult<Self> {
        Self::adapt(neuro_io::nwb::NwbZarrRecording::open_in(store, label, acquisition)?)
    }

    /// Series `series` of an opened store.
    pub fn open_series_in(
        store: Arc<dyn ReadableStorageTraits>,
        label: &str,
        series: &str,
        others: Vec<String>,
    ) -> DspResult<Self> {
        Self::adapt(neuro_io::nwb::NwbZarrRecording::open_series_in(store, label, series, others)?)
    }
}

impl RecordingSource for NwbZarrRecording {
    fn info(&self) -> &RecordingInfo {
        self.0.info()
    }

    fn read(&self, channels: &[usize], samples: Range<u64>, out: &mut [f32]) -> DspResult<()> {
        self.0.read(channels, samples, out)
    }

    fn read_stored(&self, channels: &[usize], samples: Range<u64>, out: &mut [u8]) -> DspResult<()> {
        self.0.read_stored(channels, samples, out)
    }

    fn chunk_samples(&self) -> Option<u64> {
        self.0.chunk_samples()
    }
}
