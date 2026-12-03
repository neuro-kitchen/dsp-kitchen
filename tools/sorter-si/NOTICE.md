# dspk-sort-si: notice

`dspk-sort-si` is a dspk sorter program, run on the GPU or the CPU through CubeCL. Its sorters are ports of SpikeInterface (MIT); the program is distributed under **MIT OR Apache-2.0** (`LICENSE-MIT`, `LICENSE-APACHE`).
The dspk libraries, its command line and its Python package are MIT OR Apache-2.0 and do not
contain it: `dspk sort` and the app run this program as a separate process.

Source: <https://github.com/neuro-kitchen/dsp-kitchen>, at the tag of this version (`v<version>`,
`dspk-sort-si --version`): `tools/sorter-si` and the crates below.

| Sorter | Crate | Upstream | Upstream licence |
|---|---|---|---|
| SpyKING CIRCUS 2 | `dspk-sorter-si` (`sc2`) | SpikeInterface, `sorters/internal/spyking_circus2.py` | MIT, "Copyright (c) 2019 SpikeInterface" |
| Tridesclous 2 | `dspk-sorter-si` (`tdc2`) | SpikeInterface, `sorters/internal/tridesclous2.py` | MIT, "Copyright (c) 2019 SpikeInterface" |

The shared sorter components (detection, peelers, merges, templates) are in `dspk-synapse` and
`dspk-ops`, under MIT OR Apache-2.0; the parts ported from SpikeInterface (MIT, "Copyright (c)
2019 SpikeInterface") carry its licence. Each crate's `NOTICE.md` describes how its code relates
to upstream. 
The full licence texts follow (`dspk-sort-si licenses`).
