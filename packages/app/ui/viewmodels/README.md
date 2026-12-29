# `dspk-app-viewmodels`

The desktop app's view-models (kitchen's MVVM): the shared store, one view-model per screen
(Explore and its time views, Pipeline's catalog and parameter forms, Analysis), navigation, and the
plugin contract (`plugin::AppPlugin`). What is rendered to pixels off the UI (the trace renderer,
plot frames, palettes) is here too. No drawing: tests drive them headless.

On `dspk-app-runtime`; under `dspk-app-api`. MIT OR Apache-2.0.
