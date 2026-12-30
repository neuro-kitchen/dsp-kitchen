//! The data the runtime owns: open recordings and their sources (`recording`), servers and their
//! jobs (`remote`, `jobs`), the work pool, the files written off the UI thread (`writer`), the
//! GPU device, live sources (`live`, `instrument`). The store and preferences are the
//! view-models' (`dspk-app-viewmodels`).

pub mod channel;
/// A recording converted to NWB Zarr beside it, when the user says yes.
#[cfg(not(target_family = "wasm"))]
pub mod convert;
/// The core the app works in: documents and calls, shared with whoever joins the app.
#[cfg(not(target_family = "wasm"))]
pub mod core;
pub mod device;
/// A dspk device (live source, taps, director): connect, follow, direct, live views.
#[cfg(feature = "device")]
pub mod instrument;
pub mod jobs;
pub mod live;
/// What one Open… opens from what was picked (desktop and page alike).
pub mod opening;
pub mod recording;
pub mod remote;
pub mod work_pool;
/// Files the app keeps, written off the UI thread once they stop changing.
pub mod writer;

// The files saved next to a recording are the session crate's
pub use dspk_session::derived;
pub use dspk_session::derived::{epochs, events};
