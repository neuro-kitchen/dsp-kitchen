//! Pipeline: the session's processing graph on an infinite canvas (sources, ops, views,
//! writes), the operations tree and the inspector.

pub mod canvas;
pub use dspk_app_api::screens::pipeline::{catalog, kitchen_catalog, node_params};
pub mod channel_table;
pub mod kitchen_host;
pub mod pipeline_screen;

pub use pipeline_screen::{PipelineView, ToolbarDock};
