# dspk-sorter-cli

synapse's domain part (`packages/synapse/domain/`) for the sorter programs: the table of programs
(`dspk-sort-kilosort`, `dspk-sort-ms5`, `dspk-sort-si`: which sorters each runs, its licence, its
release), the `main` every program runs on synapse's sorter contract (`describe`, `licenses`, a
subcommand per sorter whose flags come from its parameters' JSON Schema, progress as JSON lines),
and what the `dspk` command line shares with them (recording and output arguments, progress,
styles, probe presets).

Shipped with the programs and the command line, not on crates.io. MIT OR Apache-2.0.
