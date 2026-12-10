//! The desktop app's view-models (kitchen's MVVM, decision 0010): the shared store, one view-model
//! per screen (Explore, the time views, Pipeline's catalog and parameters, Analysis), navigation,
//! the plugin contract ([`plugin::AppPlugin`]) and what renders to pixels off the UI (the trace
//! renderer, plot frames, palettes). No drawing: headless tests drive them.
//!
//! On `dspk-app-runtime` (re-exported: `platform`, `sources`, the runtime's `data`).

pub use dspk_app_runtime::{platform, sources};

pub mod data;
pub mod di;
pub mod navigation;
pub mod plugin;
pub mod screens;
pub mod ui;
