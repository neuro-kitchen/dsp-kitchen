//! What a plugin of the desktop app may use (plan 52, rule 3: a plugin sees the packages and this
//! crate, nothing else of the app). The plugin contract ([`plugin::AppPlugin`],
//! [`sources::Sources`]), the store and the session ([`data::store::Store`]), navigation, the
//! platform's calls to servers, the app's UI kit (theme, widgets, panel edges, the recording
//! picker) and the panels a plugin embeds (the time view's [`screens::explore::trace::trace_panel`]).
//!
//! On `dspk-app-viewmodels` and `dspk-app-runtime`, re-exported under the paths the app uses;
//! `dspk-app-views` draws the screens on it.

pub use dspk_app_viewmodels::{data, di, navigation, platform, plugin, sources};

pub mod commands;
pub mod screens;
pub mod ui;
