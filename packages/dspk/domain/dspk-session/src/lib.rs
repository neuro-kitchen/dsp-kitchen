//! The dspk session document: what is open and how it is processed and shown, as plain
//! serializable data with no UI and no device.
//!
//! - [`session`]: the document (recordings, views, their processing and display).
//! - [`command`]: every change as a command, applied by a pure function; the app, an agent and a
//!   headless run send the same commands.
//! - [`catalog`]: the operations as kitchen's catalog, and the check of a node's parameters.
//! - [`graph`]: sources → operations → views → writes; views are compiled from it.
//! - [`recipe`]: named chains of operations kept in files.
//! - [`versions`]: which steps have a newer version of their operation, and what changed.
//! - [`timeline`]: the timeline the views share.
//! - [`epoch`]: epochs, event sets and placements as the session names them.
//! - [`derived`]: what is saved next to a recording (`<recording>.dspk.zarr`): epochs, event sets.
//! - [`results`]: how a view is written, where its files go, the project file that lists them.
//! - `convert`: a recording copied to NWB Zarr.
//! - [`paths`]: short forms of paths for messages.

pub mod catalog;
pub mod command;
// Files on disk: not in a browser
#[cfg(not(target_family = "wasm"))]
pub mod convert;
// The store next to a recording is a Zarr store on disk: not in a browser
#[cfg(not(target_family = "wasm"))]
pub mod derived;
/// In a browser there are no files next to a recording: the same names, nothing stored.
#[cfg(target_family = "wasm")]
#[path = "derived_web.rs"]
pub mod derived;
mod derived_names;
pub mod epoch;
pub mod graph;
pub mod graph_scope;
pub mod kitchen;
pub mod paths;
pub mod recipe;
pub mod results;
pub mod session;
pub mod session_meta;
pub mod timeline;
pub mod versions;

/// The form of a file kept as JSON, for the plugins' own too.
pub use dspk::io::form;
