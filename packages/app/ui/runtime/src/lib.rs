//! The desktop app's runtime: where its data comes from and where its work runs, with no view and
//! no store. The platform (desktop or a browser tab: threads, files, the GPU adapter), servers and
//! their jobs, the work pool, the files it writes, live devices, and the sources of recordings
//! (dspk-io's formats and what plugins register, [`sources`]).
//!
//! Below `dspk-app-viewmodels`; the app's plugins reach it through `dspk-app-api`.

pub mod data;
pub mod platform;
pub mod sources;
