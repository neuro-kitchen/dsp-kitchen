//! NWB recordings stored as Zarr v3 (hdmf-zarr layout). The `/units` table and `/intervals` are
//! neuro-io's (`neuro_io::nwb::read`).
//!
//! NWB acquisition series (continuous data in an NWB-zarr store), read by neuro-io and served as
//! dspk sources: electrical series in µV, rates and start times exact.

use std::ops::Range;
use std::path::Path;
use std::sync::Arc;

use dspk::io::core::Format;
use dspk::io::core::sources::{SourceEntry, SourceKind};
use dspk::io::neuro::NeuroRecording;
use dspk_ops::base::{DspResult, RationalTime, RecordingInfo, RecordingSource, SampleRate, SignalUnit};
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

pub struct Nwb;

/// Unit of the values read from `series`: electrical and volt series are scaled to µV.
fn read_unit(series: &SeriesEntry) -> SignalUnit {
    if series.neurodata_type == "ElectricalSeries" || series.unit == "volts" {
        return SignalUnit::Microvolt;
    }
    match series.unit.as_str() {
        "a.u." | "" => SignalUnit::Dimensionless,
        other => SignalUnit::Other(other.to_string()),
    }
}

impl Format for Nwb {
    fn name(&self) -> &'static str {
        "nwb"
    }

    fn detect(&self, path: &Path) -> bool {
        is_nwb_zarr(path)
    }

    fn sources(&self, path: &Path) -> DspResult<Vec<SourceEntry>> {
        list_series(path)
            .into_iter()
            .map(|s| {
                let unit = read_unit(&s);
                Ok(SourceEntry {
                    name: s.path.rsplit('/').next().unwrap_or(&s.path).to_string(),
                    kind: if s.neurodata_type == "ElectricalSeries" {
                        SourceKind::Electrical
                    } else {
                        SourceKind::from_unit(&unit)
                    },
                    channels: s.channels,
                    samples: s.samples,
                    sample_rate: SampleRate::new(s.rate)?,
                    start_time: RationalTime::from_seconds_f64(s.start_time)?,
                    format: dspk::io::neuro::sample_format(s.format)?,
                    unit,
                    id: s.path,
                })
            })
            .collect()
    }

    fn open(&self, path: &Path, id: &str) -> DspResult<Box<dyn RecordingSource>> {
        Ok(Box::new(NwbZarrRecording::open_series(path, id)?))
    }

    /// The largest `ElectricalSeries`, else the largest series.
    fn open_default(&self, path: &Path) -> DspResult<Box<dyn RecordingSource>> {
        Ok(Box::new(NwbZarrRecording::open(path)?))
    }
}
