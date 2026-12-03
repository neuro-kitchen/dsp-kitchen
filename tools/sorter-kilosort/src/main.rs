//! `dspk-sort-kilosort`: Kilosort4 and EMUsort on the GPU or CPU (GPL-3.0), a separate program on dspk's sorter protocol
//! (`dspk-sort-kilosort describe`, `dspk-sort-kilosort <sorter> <recording> -o <out>`; `dspk_sorter_cli`). `dspk sort` and the
//! app run it as a process, never link it.

/// The licence texts that travel with this program.
const LICENSES: [(&str, &str); 4] = [
    ("GNU General Public License v3 (this program; Kilosort4, EMUsort)", include_str!("../LICENSE")),
    (
        "Apache License 2.0 (dspk code, also under MIT)",
        include_str!("../../../packages/synapse/lib/dspk-synapse/LICENSE-APACHE"),
    ),
    (
        "MIT License (dspk code, also under Apache-2.0)",
        include_str!("../../../packages/synapse/lib/dspk-synapse/LICENSE-MIT"),
    ),
    (
        "MIT License of SpikeInterface (ports in dspk-ops and dspk-synapse)",
        include_str!("../../../packages/synapse/lib/dspk-synapse/LICENSE-SPIKEINTERFACE"),
    ),
];

fn main() {
    dspk_sorter_cli::main(dspk_sorter_cli::Program {
        entry: dspk_sorter_cli::program_of("kilosort4").expect("in the program table"),
        about: "Kilosort4 and EMUsort on the GPU or CPU (GPL-3.0)",
        sorters: &[&dspk_sorter_kilosort::contract::Kilosort4Sorter, &dspk_sorter_kilosort::contract::EmusortSorter],
        licenses: &LICENSES,
        notice: include_str!("../NOTICE.md"),
    })
}
