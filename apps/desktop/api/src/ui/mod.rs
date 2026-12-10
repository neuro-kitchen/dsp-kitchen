//! The desktop app's UI kit, shared by its screens and its plugins: theme, widgets, panel edges,
//! the recording picker, the bundled assets; plot frames and parameter forms from the view-models.

pub use dspk_app_viewmodels::ui::{param_editor, plot};

pub mod assets;
pub mod panel_edge;
pub mod range;
pub mod recording_picker;
pub mod theme;
pub mod widgets;
