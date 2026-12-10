//! What the sorter programs (`tools/sorter-*`) and the `dspk` command line share: the table of
//! sorter programs ([`programs`]), the `main` every program runs on synapse's sorter contract
//! ([`program`]: `describe`, `licenses`, a subcommand per sorter whose flags come from its
//! parameters' JSON Schema, [`flags`]), and the arguments and output both use: which recording,
//! source, probe and time window, where to write ([`recording`]), probe presets ([`probe`]),
//! progress on the terminal or as JSON lines ([`progress`]), terminal styles ([`style`]).

pub mod flags;
pub mod probe;
pub mod program;
pub mod programs;
pub mod progress;
pub mod recording;
pub mod stages;
pub mod style;

pub use program::{Program, main};
pub use programs::{PROGRAMS, SorterProgram, all_sorters, program_of};
