//! synapse's domain: what the apps share about electrophysiology, as data, with no UI.
//!
//! - [`curation::views`]: the Curation views' charts for the units selected, from a sorting (and,
//!   for waveforms and features, windows of its recording); the same in the app and on a server.
//! - [`curation::charts`]: those charts as data (layers in the data's units, axes, grids).
//! - [`curation::table`]: the unit table (a kitchen-table table: one row per unit, its metrics).
//! - [`curation::service`]: the curation a server computes for a page it serves.
//! - [`curation::document`], [`curation::methods`], [`curation::open`]: a curation as a document of
//!   kitchen's runtime, edited by several at once, the calls that read it, and the open ones.
//! - `plug` (not in a browser): all of it registered to dspk's core ([`dspk_core`]), for a program
//!   with or without a window.
//! - [`sorting`]: running the sorter programs: a run as plain data, launched, followed, recorded.
//!
//! The operations on a sorting (merge, split, labels, metrics, the per-unit numbers the views plot) are dspk-synapse's
//! ([`dspk_synapse::curation`]).

pub mod curation {
    pub mod alone;
    pub mod channel;
    pub mod charts;
    pub mod document;
    pub mod labels;
    pub mod methods;
    pub mod open;
    pub mod service;
    pub mod table;
    #[cfg(test)]
    pub(crate) mod testing;
    pub mod views;
}
#[cfg(not(target_family = "wasm"))]
pub mod plug;
pub mod sorting;
