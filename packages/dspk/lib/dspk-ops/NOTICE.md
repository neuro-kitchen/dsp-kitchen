# Notice

These files are ported from SpikeInterface, <https://github.com/SpikeInterface/spikeinterface>,
licensed under the MIT License, "Copyright (c) 2019 SpikeInterface". Its licence text, which must
accompany these ports, is in `LICENSE-SPIKEINTERFACE` (an exact copy of upstream's `LICENSE`):

- `src/peaks/exclusive.rs` — locally exclusive peak selection (`sortingcomponents/peak_detection`)
- `src/events/detect/locally_exclusive.rs` — locally exclusive detection on the device (the same
  module)
- `src/linalg/omp.rs`, `src/linalg/kernels/omp.rs` — the circus-omp peeler
  (`sortingcomponents/matching/circus.py`)
- `src/linalg/local_svd.rs`, `src/linalg/kernels/local_svd.rs` — features of peaks on neighbouring
  channels (`sortingcomponents/waveforms/peak_svd.py`)
- `src/math/binomial.rs` — the binomial tail interpolated at a non-integer number of trials
  (`curation/auto_merge.py` `binom_sf`)
- `src/cluster/subsample.rs` — uniform peak selection (`sortingcomponents/peak_selection`)

Where other files follow a library's behaviour (SciPy, SpikeInterface, Kilosort4's paper), they are
written for dspk from its documentation and say so where it matters. The rest of the crate is
written for dspk and distributed under MIT OR Apache-2.0 (`LICENSE-MIT`, `LICENSE-APACHE`).
