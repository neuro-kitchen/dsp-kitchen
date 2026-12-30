//! One module per command (file name = command name); each defines its arguments and `run`.

pub mod autotune;
pub mod benchmark;
pub mod convert;
pub mod detect;
#[cfg(feature = "device")]
pub mod device;
pub mod doctor;
pub mod generate;
#[cfg(feature = "hub")]
pub mod hub;
pub mod inspect;
pub mod mcp;
pub mod net;
pub mod open;
pub mod probe;
/// Recording and output arguments: shared with the sorter programs ([`dspk_sorter_cli::recording`]).
pub use dspk_sorter_cli::recording;
pub mod run;
pub mod sort;
pub mod sorters;
pub mod spec;
