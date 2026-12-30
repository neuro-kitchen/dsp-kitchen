//! Sorting a recording with the sorter programs (`dspk-sort-kilosort`, GPL-3.0; `dspk-sort-ms5`;
//! `dspk-sort-si`: separate processes, never linked), for every interface: the app, a server and
//! the command line. No window and no store here.
//!
//! - [`request`]: what a run is asked to do, as plain data ([`SortRequest`]);
//! - [`programs`], [`released`]: the sorter programs found and installed;
//! - [`mod@describe`]: the sorters they run and their parameters;
//! - [`names`], [`run_name`]: how runs are named, where they go, and their names read back;
//! - [`command`]: the command line of a request, as each launcher writes it ([`Launcher`]);
//! - [`progress`]: the program's lines read back ([`SortProgress`]);
//! - [`mod@launch`]: runs a request to its end, with progress and one way to cancel;
//! - [`record`]: what a run was asked to do, kept in its sorting (`dspk-run.json`);
//! - `calls` (not in a browser): all of it as calls of the core, a sort as one of its runs;
//! - [`presets`]: named sets of a sorter's changed parameters.

// Calls of the core: a folder on disk
#[cfg(not(target_family = "wasm"))]
pub mod calls;
pub mod command;
pub mod describe;
pub mod launch;
pub mod names;
pub mod presets;
pub mod programs;
pub mod progress;
pub mod record;
// Downloads and programs beside this one: not in a browser
#[cfg(not(target_family = "wasm"))]
pub mod released;
pub mod request;
pub mod run_name;

pub use command::Launcher;
pub use launch::{Ended, LaunchError, launch};
pub use progress::{SortDone, SortEvent, SortProgress};
pub use request::{Parameter, SortInput, SortRequest};
