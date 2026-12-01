# dspk-sort-ms5: notice

`dspk-sort-ms5` is a dspk sorter program, run on the GPU or the CPU through CubeCL. It contains MountainSort 5 and isosplit6, licensed under the Apache License 2.0, so the program is distributed under **Apache-2.0** (`LICENSE`).
The dspk libraries, its command line and its Python package are MIT OR Apache-2.0 and do not
contain it: `dspk sort` and the app run this program as a separate process.

Source: <https://github.com/neuro-kitchen/dsp-kitchen>, at the tag of this version (`v<version>`,
`dspk-sort-ms5 --version`): `tools/sorter-ms5` and the crates below.

| Sorter | Crate | Upstream | Upstream licence |
|---|---|---|---|
| MountainSort 5 | `dspk-sorter-ms5` | <https://github.com/flatironinstitute/mountainsort5> v0.5.9; isosplit6 <https://github.com/magland/isosplit6> (Jeremy Magland, Flatiron Institute) | Apache-2.0 |

The shared sorter components (detection, peelers, merges, templates) are in `dspk-synapse` and
`dspk-ops`, under MIT OR Apache-2.0; the parts ported from SpikeInterface (MIT, "Copyright (c)
2019 SpikeInterface") carry its licence. Each crate's `NOTICE.md` describes how its code relates
to upstream. 
The full licence texts follow (`dspk-sort-ms5 licenses`).
