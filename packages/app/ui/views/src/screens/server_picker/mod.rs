//! Open from server (File menu): a file window in the manner of the Mac's. Servers, favorite
//! folders and recent recordings on the left; the folder as icons, a list or columns; Open at the
//! bottom (a sorting opens in Curation). The window and its panels resize.

pub mod model;
mod view;

pub use view::{PickerEvent, ServerPicker};
