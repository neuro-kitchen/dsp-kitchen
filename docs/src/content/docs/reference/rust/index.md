---
title: Rust API
description: "A map of the dsp-kitchen crates, linking to their documentation on docs.rs."
sidebar:
  label: Overview
  order: 0
---

The full Rust API is on docs.rs. This page says where to start. The stable parts are [`dspk`](https://docs.rs/dspk), one crate with a feature per part, on
`dspk-ops`; pipelines and network sessions change often and are crates of their own.

| Crate | What it is |
|---|---|
| [`dspk`](https://docs.rs/dspk) | `core` and `ops` (always), `io` (raw binary, Zarr), `view` (envelopes, pyramids), `hub` (verified downloads), `table`: a feature each |
| [`dspk-pipeline`](https://docs.rs/dspk-pipeline) | Pipelines as data: plan, many inputs, merges, provenance |
| [`dspk-stream`](https://docs.rs/dspk-stream) | Network sessions for continuous signals (QUIC + TLS, protobuf); with `live`, the device library |
| [`dspk-ops`](https://docs.rs/dspk-ops) | The base types (`base`: recordings, buffers, time, windows, compute targets) and the operations: filters, resampling, spatial operators, linear algebra, statistics, peaks, device pipelines |
| [`dspk-synapse`](https://docs.rs/dspk-synapse) | Electrophysiology: formats, probes, detection, clustering, matching, metrics |
| [`dspk-synapse-ml`](https://docs.rs/dspk-synapse-ml) | Pretrained models and their runtime |
| [`dspk-sorter-kilosort`](https://docs.rs/dspk-sorter-kilosort) | Kilosort4 and EMUsort (GPL-3.0) |
| [`dspk-sorter-ms5`](https://docs.rs/dspk-sorter-ms5) | MountainSort 5 (Apache-2.0) |
| [`dspk-sorter-si`](https://docs.rs/dspk-sorter-si) | SpyKING CIRCUS 2 and Tridesclous 2 |
| [`dspk-app-api`](https://docs.rs/dspk-app-api) | What a plugin of the app may use (the plugin interface, the store, the UI kit) |
| [`dspk-app-views`](https://docs.rs/dspk-app-views) | The app's frame, screens and commands |

## In `dspk-ops`

| Need | Module | Start with |
|---|---|---|
| Chain preprocessing steps | `pipeline` | `Pipeline`, `PipelineStage` |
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
