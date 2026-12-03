//! `dspk-sort-ms5`: MountainSort 5 on the GPU or CPU (Apache-2.0), a separate program on dspk's sorter protocol
//! (`dspk-sort-ms5 describe`, `dspk-sort-ms5 <sorter> <recording> -o <out>`; `dspk_sorter_cli`). `dspk sort` and the
//! app run it as a process, never link it.

/// The licence texts that travel with this program.
const LICENSES: [(&str, &str); 4] = [
    ("Apache License 2.0 (this program; MountainSort 5 and isosplit6, dspk-sorter-ms5)", include_str!("../LICENSE")),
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
        entry: dspk_sorter_cli::program_of("mountainsort5").expect("in the program table"),
        about: "MountainSort 5 on the GPU or CPU (Apache-2.0)",
        sorters: &[&dspk_sorter_ms5::contract::Mountainsort5Sorter],
        licenses: &LICENSES,
        notice: include_str!("../NOTICE.md"),
    })
}
