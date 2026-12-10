//! Pipeline: the session's processing graph on kitchen's canvas (`kitchen-pipeline`), with
//! dsp-kitchen's operations, recipes, channel table and runs (`kitchen_host`).

pub use dspk_app_api::screens::pipeline::{catalog, kitchen_catalog, node_params};
pub mod channel_table;
pub mod kitchen_host;
pub mod source_range;

pub use kitchen_host::KitchenPipeline;
