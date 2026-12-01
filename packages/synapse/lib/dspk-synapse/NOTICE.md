# Notice

These files are ported from SpikeInterface, <https://github.com/SpikeInterface/spikeinterface>,
licensed under the MIT License, "Copyright (c) 2019 SpikeInterface". Its licence text, which must
accompany these ports, is in `LICENSE-SPIKEINTERFACE` (an exact copy of upstream's `LICENSE`):

- `src/detection/exclusive.rs`, `src/detection/matched.rs` — locally exclusive and matched-filter
  peak detection (`sortingcomponents/peak_detection`)
- `src/extraction/prototype.rs` — the detection prototype (`sortingcomponents/tools.py`)
- `src/clustering/split.rs`, `src/clustering/automerge.rs` — the iterative cluster split
  (`sortingcomponents/clustering/itersplit_tools.py`) and the auto-merge (`curation/auto_merge.py`)
- `src/matching/tdc_peeler.rs` — the tdc peeler (`sortingcomponents/matching/tdc_peeler.py`)
- `src/templates/sparse.rs` — cluster templates, their cleaning, merging and similarity
  (`sortingcomponents/clustering/tools.py`, `merging_tools.py`, `postprocessing/template_similarity.py`)

The generic parts of these ports (the locally exclusive rule, circus-omp, the local SVD, uniform
peak selection, the interpolated binomial tail) are in `dspk-ops`, with the same notice there.

The rest of the crate is written for dspk. The crate is distributed under MIT OR Apache-2.0
(`LICENSE-MIT`, `LICENSE-APACHE`). Ports of other projects' code live in the sorter crates that
use them, under those projects' licences (e.g. isosplit6, Apache-2.0, in `dspk-sorter-ms5`).
