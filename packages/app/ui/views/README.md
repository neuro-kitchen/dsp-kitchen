# `dspk-app-views`: the screens of DSP App

The views of [`dspk-app`](https://crates.io/crates/dspk-app), the workbench for any multichannel
signal: kitchen-shell's frame, the Explore, Pipeline and Analysis workspaces, Settings, devices and
servers, and the app's commands (declared once for menus, keys, search and agents). They draw the
view-models of `dspk-app-viewmodels` through `dspk-app-api`; the plugins (electrophysiology:
`dspk-app-synapse`) see the API only.

To use the app, install `dspk-app`; this crate is its library. MIT OR Apache-2.0.
