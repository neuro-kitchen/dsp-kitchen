---
title: Architecture
description: "The crates, what depends on what, and the rules that keep them apart."
sidebar:
  order: 1
---

```text
dspk-ops         the base types (recordings, buffers, time, windows, compute targets: `base`) and the
                 CubeCL operations (filters, resampling, spatial, linalg, statistics, peaks)
   └─ dspk       the stable parts, a feature each: io (raw binary, Zarr), view (envelopes,
         │       pyramids), table
         └─ dspk-pipeline      pipelines as data: specs, plans, many inputs, provenance
               └─ dspk-stream  QUIC + TLS sessions, the server's protocol; `live`: devices

dspk-core        the work on a folder with no window: documents, recordings, the plugs registered to it,
                 behind kitchen's runtime API (`dspk mcp`)

dspk-hub         verified downloads: the catalog, the cache, released programs

dspk-synapse     electrophysiology on dspk, one module per stage: detection, extraction, features,
   │             spatial, clustering, matching, templates, metrics, curation; io, probe, emg; the
   │             sorter contract
   ├─ dspk-synapse-ml         pretrained models
   ├─ dspk-sorter-{kilosort, ms5, si}     one crate per upstream project
   └─ dspk-electrophysiology, dspk-sorter-cli     the Curation views; the sorter programs' main

apps: dspk-cli, dspk-app (+ dspk-app-views, -api, -viewmodels, -runtime, dspk-app-synapse), dspk-live,
the Python package; tools: the sorter programs (dspk-sort-kilosort, -ms5, -si)
```

## Folders

| Folder | Holds |
|---|---|
| `packages/dspk/` | `lib/` (dspk-ops, dspk, dspk-pipeline, dspk-stream), `domain/` (dspk-session, dspk-core) |
| `packages/hub/` | `lib/` (dspk-hub) |
| `packages/synapse/` | `lib/` (dspk-synapse, -ml), `sorters/`, `domain/` (dspk-electrophysiology, dspk-sorter-cli) |
| `packages/python/` | The Python package `dspk`: `bindings/` (dspk-py-core, dspk-py-synapse, the wheel's crate dspk-py), `python/dspk` (the Python code), `tests/`, and the dspk-synapse and dspk-app wheels |
| `apps/desktop/` | The workbench: runtime, view-models, the plugin API, views, the binaries, the browser build, `plugins/synapse` |
| `apps/live/`, `apps/cli/` | The live app (and the `dspk-device` program), the command line |
| `tools/` | Programs the apps run: one per sorter family, each under its upstream's licence (never linked) |
| `playground/`, `benchmarks/`, `plating/` | The course, the measurements, and their shared plots |

`cargo xtask check-layers` holds every crate to the rules of its folder: packages see packages,
apps see packages, a plugin sees its app's `api/` only, tools see packages only.

## Rules that keep it together

- **One kernel source.** A kernel is written once, in CubeCL, and runs everywhere. Host versions exist
  only as test references.
- **A window crosses each way at most once.** Stages stay on the device between upload and download.
- **Stored type to the device.** Recordings aren't converted on the host.
- **Viewing lives in one place.** `dspk`'s `view` holds it, whether for the app or a remote viewer.
- **The app only draws.** Analysis comes from `dspk-synapse` and `dspk-ops`.
- **Plugins are compiled in.** The core handles any multi-channel signal; plugins bring a domain.
- **Licences stay separated.** Nothing MIT or Apache-licensed links `dspk-sorter-kilosort`: it reaches
  users through the separate `dspk-sort-kilosort` program.
- **Every setting has a visible default**: a config field, or a Python keyword with its default in the
  signature.
