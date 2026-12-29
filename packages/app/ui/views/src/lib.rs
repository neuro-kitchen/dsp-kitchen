//! The desktop app's views: kitchen-shell's frame and the screens (Explore, Pipeline, Analysis,
//! Settings, devices, servers), drawing the view-models of `dspk-app-viewmodels` through
//! `dspk-app-api`; the app's commands (declared once for kitchen-shell's menus, keys, search and
//! agents). The `dspk-app` binary and the browser build are these views plus the plugins they are
//! built with.

pub use dspk_app_api::{data, di, navigation, platform, plugin, sources, ui};

pub mod app;
pub mod commands;
pub mod screens;
