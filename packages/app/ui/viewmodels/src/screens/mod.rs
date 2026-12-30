//! One view-model per screen; the screens that draw them are `dspk-app-views`'.

pub mod analytics;
pub mod explore;
pub mod pipeline;
#[cfg(not(target_family = "wasm"))]
pub mod versions;
