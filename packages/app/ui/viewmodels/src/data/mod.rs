//! The shared app state (`store`), what is remembered between runs (`preferences`, `settings`,
//! `history`) and the background services (`services`), on the runtime's data (re-exported here:
//! `recording`, `remote`, `jobs`, `work_pool`, …). Screens reach it through view-models only.

pub use dspk_app_runtime::data::*;

pub mod history;
pub mod preferences;
pub mod services;
pub mod settings;
pub mod store;
