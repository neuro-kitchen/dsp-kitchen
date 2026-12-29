//! synapse's domain: what the apps share about electrophysiology, as data, with no UI.
//!
//! - [`curation::views`]: the Curation views' charts for the units selected, from a sorting (and,
//!   for waveforms and features, windows of its recording); the same in the app and on a server.
//! - [`curation::charts`]: those charts as data (layers in the data's units, axes, grids).
//! - [`curation::table`]: the unit table (a kitchen-table table: one row per unit, its metrics).
//! - [`curation::service`]: the curation a server computes for a page it serves.
//! - [`sorting`]: running the sorter programs: a run as plain data, launched, followed, recorded.
//!
//! The operations on a sorting (merge, split, labels, metrics, the per-unit numbers the views plot) are dspk-synapse's
//! ([`dspk_synapse::curation`]).

pub mod curation {
    pub mod channel;
    pub mod charts;
    pub mod service;
    pub mod table;
    pub mod views;
}
pub mod sorting;
