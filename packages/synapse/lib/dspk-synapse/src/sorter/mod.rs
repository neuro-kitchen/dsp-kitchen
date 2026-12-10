//! The bridge between synapse and the sorter crates (`dspk-sorter-kilosort`, `dspk-sorter-ms5`,
//! `dspk-sorter-si`), each of which holds only its own algorithms, under its upstream's licence:
//!
//! - [`contract`]: what every sorter crate implements ([`Sorter`]: `info` with its parameters'
//!   JSON Schema, `run` with JSON parameters).
//! - [`result`]: the common result of a sort ([`SorterResult`]) and its conversion to a
//!   `SortingOutput`.
//!
//! Their building blocks are synapse's stages ([`crate::detection`], [`crate::clustering`],
//! [`crate::matching`], [`crate::templates`]); device windows are dspk-ops'
//! ([`dspk_ops::stages::windows`]).

pub mod contract;
pub mod result;

pub use contract::{Sorter, SorterInfo, SorterInput, describe_config, read_config};
pub use result::{AmplitudeScale, SorterResult};
