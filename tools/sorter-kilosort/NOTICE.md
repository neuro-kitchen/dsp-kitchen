# dspk-sort-kilosort: notice

`dspk-sort-kilosort` is a dspk sorter program, run on the GPU or the CPU through CubeCL. It contains Kilosort4 and EMUsort, licensed under the GNU General Public License v3, so the program as a whole is distributed under **GPL-3.0** (`LICENSE`).
The dspk libraries, its command line and its Python package are MIT OR Apache-2.0 and do not
contain it: `dspk sort` and the app run this program as a separate process.

Source: <https://github.com/neuro-kitchen/dsp-kitchen>, at the tag of this version (`v<version>`,
`dspk-sort-kilosort --version`): `tools/sorter-kilosort` and the crates below.

| Sorter | Crate | Upstream | Upstream licence |
|---|---|---|---|
| Kilosort4 | `dspk-sorter-kilosort` (`ks4`) | <https://github.com/MouseLand/Kilosort> v4.1.3 (Pachitariu et al., Nature Methods 2024) | GPL-3.0 |
| EMUsort | `dspk-sorter-kilosort` (`emusort`) | <https://github.com/snel-repo/EMUsort> `a06bb60` (O'Connell et al., eLife 2026) | GPL-3.0 |

The shared sorter components (detection, peelers, merges, templates) are in `dspk-synapse` and
`dspk-ops`, under MIT OR Apache-2.0; the parts ported from SpikeInterface (MIT, "Copyright (c)
2019 SpikeInterface") carry its licence. Each crate's `NOTICE.md` describes how its code relates
to upstream. Kilosort4's predefined universal templates (`wTEMP.npz`) are not included: they are downloaded from their upstream location through `dspk-hub` when asked for and checked by SHA-256.

The full licence texts follow (`dspk-sort-kilosort licenses`).
