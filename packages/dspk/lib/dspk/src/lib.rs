//! dspk: multi-channel signal processing written once in CubeCL, run on any GPU (wgpu, CUDA, HIP)
//! or the CPU, with the device chosen at run time.
//!
//! The stable parts of dspk, one crate with features, on [`ops`] (`dspk-ops`: the base types and the CubeCL operations).
//! Default features: `wgpu`, `cuda`, `cpu`, `zarr`.
//!
//! | Module | Feature | Contents |
//! |---|---|---|
//! | [`core`] | always | recordings, buffers, time, windows, compute targets (`dspk_ops::base`) |
//! | [`ops`] | always | filters, resampling, linear algebra, statistics, peaks, spatial operators |
//! | [`io`] | always (`zarr`, `zarr-read`) | file formats (raw binary, Zarr), detection, chunk cache |
//! | `view` | `view` (`view-gpu`: pyramids on the device) | min/max envelopes and pyramids |
//! | `io::live` | `live-source` | the minimal sensor format and live sources |
//! | `hub` | `hub` (`hub-synapse`: its data catalogs) | verified downloads of published artifacts |
//! | `table` | `table` (not in a browser) | tables (Polars data frames) |
//!
//! What changes often has its own crate, so an edit rebuilds less: `dspk-pipeline` (pipelines as
//! data: plan, many inputs, merges, provenance) and `dspk-stream` (network sessions for continuous
//! signals and, with `live`, the device library). Electrophysiology is `dspk-synapse`, on this crate; the spike sorters are separate crates, each
//! under its upstream's licence: `dspk-sorter-kilosort` (GPL-3.0), `dspk-sorter-ms5` (Apache-2.0),
//! `dspk-sorter-si` (MIT OR Apache-2.0).
//!
//! # Start here
//!
//! [`ops::Pipeline`] chains operations on the device; the guides and every operation are in the
//! [documentation](https://neuro-kitchen.github.io/dsp-kitchen/).
//!
//! Early development (0.0.x): APIs change between releases.

pub use dspk_ops as ops;
pub use dspk_ops::base as core;

#[cfg(feature = "hub")]
pub mod hub;
pub mod io;
#[cfg(all(feature = "table", not(target_family = "wasm")))]
pub mod table;
#[cfg(feature = "view")]
pub mod view;
