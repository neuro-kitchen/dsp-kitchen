# `dspk-app-runtime`

The desktop app's runtime: where its data comes from and where its work runs, with no view and no
store. The platform (desktop or a browser tab), servers and their jobs, the work pool, the files
the app writes, live devices, and the sources of recordings: dspk-io's formats and the openers and
synthetic recordings plugins register (`sources`).

Below `dspk-app-viewmodels`; plugins reach it through `dspk-app-api`. MIT OR Apache-2.0.
