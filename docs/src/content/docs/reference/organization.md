---
title: Crates and organization
description: "Every crate and folder of dsp-kitchen, and which are published."
sidebar:
  label: Organization
  order: 1
---

Published on crates.io: `dspk`, `dspk-ops`, `dspk-synapse`, `dspk-synapse-ml`, `dspk-hub`. On PyPI:
`dspk`, `dspk-synapse`, `dspk-app`. "With the app" means it ships inside the desktop app; "in the
repository" means it is used from a clone, not published.

| Folder | Package | What it is | Published |
|---|---|---|---|
| `packages/hub/lib/` | `dspk-hub` | Verified downloads: the model and data catalog, the cache, released programs (the sorter programs' installer) | crates.io |
| `packages/dspk/lib/` | `dspk` | The stable parts, a feature each: `io` (raw binary, Zarr, format detection, chunk cache), `view` (min/max envelopes and pyramids) | crates.io |
| | `dspk-pipeline` | Pipelines as data (JSON / TOML specs): plan, many inputs, merges, provenance | in the repository |
| | `dspk-stream` | Network sessions for continuous signals (QUIC + TLS, WebTransport, protobuf); with `live`, a device next to a sensor | in the repository |
| | `dspk-ops` | The base types (recordings, buffers, exact time and sample rates, windows, compute targets) and the operations: filters, resampling, spatial operators, linear algebra, statistics, peaks, device pipelines | crates.io |
| `packages/dspk/domain/` | `dspk-session` | The session document: what the app, an agent or a headless run edits | with the app |
| | `dspk-core` | The work on a folder with no window: its documents, its recordings and the calls plugs register, behind kitchen's runtime API; what `dspk mcp` gives an agent | with the app |
| `packages/synapse/lib/` | `dspk-synapse` | Electrophysiology, one module per stage: detection, extraction, features, spatial, clustering, matching, templates, metrics, curation; NWB, SpikeGLX, mtscomp and sorting files; probes; HD-EMG; the sorter contract | crates.io |
| `packages/synapse/domain/` | `dspk-electrophysiology` | The Curation views and the unit table, for the app | with the app |
| | `dspk-sorter-cli` | What every sorter program shares: the sorter protocol, flags from each sorter's JSON Schema | with the programs |
| `packages/synapse/lib/` | `dspk-synapse-ml` | Pretrained models (DARTsort, SpikeNet2, UnitRefine) and their runtime | crates.io |
| `packages/synapse/sorters/` | `dspk-sorter-kilosort` | Kilosort4 and EMUsort (features `ks4`, `emusort`; GPL-3.0) | in the repository |
| | `dspk-sorter-ms5` | MountainSort 5, with isosplit6 (Apache-2.0) | in the repository |
| | `dspk-sorter-si` | SpikeInterface's SpyKING CIRCUS 2 and Tridesclous 2 (features `sc2`, `tdc2`) | in the repository |
| `packages/python/` | `dspk-py` | The Python package `dspk` (and the dspk-synapse, dspk-app wheels) | PyPI |
| | `dspk-py-core`, `dspk-py-synapse` | dspk's and synapse's Python bindings, in `bindings/` | |
| `apps/desktop/` | `dspk-app` | Desktop workbench: Explore, Pipeline, Sorting, Curation ([README](https://github.com/neuro-kitchen/dsp-kitchen/blob/main/apps/desktop/app/README.md)) | with the app |
| | `dspk-app-views` | The app's frame, screens and commands | with the app |
| | `dspk-app-api` | What a plugin of the app may use: the plugin contract, the store, the UI kit | with the app |
| | `dspk-app-viewmodels` | The store and one view-model per screen; no drawing | with the app |
| | `dspk-app-runtime` | The platform, servers and jobs, work pool, the sources plugins register | with the app |
| | `dspk-app-web`, `dspk-engine-web` | The app in a browser tab and its engine worker (WebAssembly) | GitHub Pages |
| `apps/desktop/plugins/` | `dspk-app-synapse` | The app's electrophysiology plugin: probes, sortings, Sorting and Curation | with the app |
| `apps/live/` | `dspk-live` | The live app: devices, streaming, director and viewers; the `dspk-device` program | GitHub release |
| `apps/cli/` | `dspk-cli` | The `dspk` command line: `dspk run`, `dspk sort`, `dspk doctor`, … | built from source |
| `tools/` | `dspk-sort-kilosort`, `dspk-sort-ms5`, `dspk-sort-si` | One program per sorter family, each under its upstream's licence, run by `dspk sort` | GitHub release |
| `playground/` | | Worked examples as `# %%` cells and pipeline specs ([README](https://github.com/neuro-kitchen/dsp-kitchen/blob/main/playground/README.md)) | |
| `benchmarks/` | | Timings and validations against scipy and other sorters ([README](https://github.com/neuro-kitchen/dsp-kitchen/blob/main/benchmarks/README.md)) | |

## Build and test

Every crate builds with wgpu, CUDA and the CPU runtime by default, in one profile (`validate`):

```bash
cargo vb                         # cargo xtask build: the workspace
cargo vt                         # cargo xtask test: everything that builds with it
cargo vt -- view::               # narrow by test name, never by -p (-p resolves other features)
cargo xtask check-layers         # every crate in its folder's rules (kitchen.toml)
```

Each kernel is tested on every runtime compiled in (`DSPK_TEST_RUNTIMES=cuda` limits a run to one).
