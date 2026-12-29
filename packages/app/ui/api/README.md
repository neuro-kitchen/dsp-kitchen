# `dspk-app-api`

What a plugin of the desktop app may use, and nothing else of the app: the plugin contract
(`AppPlugin`, `Sources`), the store and the session, navigation, the platform's calls to servers,
the app's UI kit (theme, widgets, panel edges, the recording picker) and the panels a plugin embeds
(the time view's `trace_panel`). `cargo xtask check-layers` holds a plugin to this crate.

On `dspk-app-viewmodels` and `dspk-app-runtime`; `dspk-app-views` draws the screens on it.
MIT OR Apache-2.0.
