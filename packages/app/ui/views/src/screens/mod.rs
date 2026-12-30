//! The screens, one folder each (Kotlin Compose Multiplatform style): each owns its state, events,
//! view model, screen and screen-local components.

pub mod analytics;
#[cfg(feature = "device")]
pub mod devices;
pub mod explore;
pub mod floating;
pub mod pipeline;
pub mod server_picker;
pub mod session_info;
pub mod settings;
pub mod versions;
