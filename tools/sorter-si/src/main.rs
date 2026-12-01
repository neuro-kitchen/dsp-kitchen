//! `dspk-sort-si`: SpyKING CIRCUS 2 and Tridesclous 2 on the GPU or CPU (MIT OR Apache-2.0), a separate program on dspk's sorter protocol
//! (`dspk-sort-si describe`, `dspk-sort-si <sorter> <recording> -o <out>`; `dspk_sorter_cli`). `dspk sort` and the
//! app run it as a process, never link it.

/// The licence texts that travel with this program.
const LICENSES: [(&str, &str); 3] = [
    ("MIT License (this program; dspk code, also under Apache-2.0)", include_str!("../LICENSE-MIT")),
    ("Apache License 2.0 (this program; dspk code, also under MIT)", include_str!("../LICENSE-APACHE")),
    (
        "MIT License of SpikeInterface (ports in dspk-ops and dspk-synapse, and this program's sorters)",
        include_str!("../../../packages/synapse/lib/dspk-synapse/LICENSE-SPIKEINTERFACE"),
    ),
];

fn main() {
    dspk_sorter_cli::main(dspk_sorter_cli::Program {
        entry: dspk_sorter_cli::program_of("spykingcircus2").expect("in the program table"),
        about: "SpyKING CIRCUS 2 and Tridesclous 2 on the GPU or CPU (MIT OR Apache-2.0)",
        sorters: &[&dspk_sorter_si::contract::Spykingcircus2Sorter, &dspk_sorter_si::contract::Tridesclous2Sorter],
        licenses: &LICENSES,
        notice: include_str!("../NOTICE.md"),
    })
}
