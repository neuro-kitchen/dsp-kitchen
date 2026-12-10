---
title: Rust API
description: "A map of the dsp-kitchen crates, linking to their documentation on docs.rs."
sidebar:
  label: Overview
  order: 0
---

The Rust API is on docs.rs; this page says where to start. Published, at 0.0.16:

| Crate | What it is |
|---|---|
| [`dspk`](https://docs.rs/dspk) | `core` and `ops` (always), `io` (raw binary, Zarr; features `zarr`, `zarr-read`), `view` (envelopes, pyramids; `view-gpu` on the device) |
| [`dspk-ops`](https://docs.rs/dspk-ops) | The base types (`base`: recordings, buffers, time, windows, compute targets) and the operations: filters, resampling, spatial operators, linear algebra, statistics, peaks, device pipelines |
| [`dspk-synapse`](https://docs.rs/dspk-synapse) | Electrophysiology: formats, probes, detection, clustering, matching, metrics; the sorter contract |
| [`dspk-synapse-ml`](https://docs.rs/dspk-synapse-ml) | Pretrained models and their runtime |
| [`dspk-hub`](https://docs.rs/dspk-hub) | Verified downloads: the model and data catalog, the cache, released programs |

The rest (`dspk-pipeline`, `dspk-stream`, the sorter crates, the app's crates) is used from the
repository; each crate's docs: `cargo doc --open -p <crate>`. Every crate and folder:
[Organization](/dsp-kitchen/reference/organization/).

## In `dspk-ops`

| Need | Module | Start with |
|---|---|---|
| Chain preprocessing steps | `stages` | `StageChain`, `Stage` |
| Filters | `filter` | `FilterSpec`, `execute_filter` |
| Mix channels | `spatial` | `SpatialWhitening`, `SurfaceLaplacian` |
| Noise, percentiles, element-wise math | `math` | `estimate_noise_std`, `execute_channel_mad` |
| Matrix products, PCA, ICA | `linalg` | `PcaModel`, `matmul` |
| Peaks | `peaks` | `find_peak_candidates` |
| Resampling | `resampler` | `execute_resample_poly` |

## Conventions

- Data is a `[channels, samples]` buffer, channel-major.
- Functions take a CubeCL `Client`: `ComputeTarget::from_env()?.client()?` picks the runtime named by
  `DSPK_RUNTIME`, or else the first compiled in.
- Functions on device buffers start with `execute_`. Data comes first with its shape, then
  `sample_rate`, then one settings struct.
