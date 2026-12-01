//! NWB recordings stored as Zarr v3 (hdmf-zarr layout). The `/units` table and `/intervals` are
//! neuro-io's (`neuro_io::nwb::read`).

pub mod acquisition;
mod format;

pub use acquisition::{NwbZarrRecording, SeriesEntry, is_nwb_zarr, list_series, list_series_in};
pub use format::Nwb;
