# dsp-kitchen's architecture

dsp-kitchen follows kitchen's standard: folders are layers, and the layers are data in
`kitchen.toml`. `cargo xtask check-layers` holds every crate to its layer, in CI next to
`cargo deny`. A crate depends on crates in its own layer or below, never above. An upward
dependency that still exists is listed in `kitchen.toml` with the batch that removes it.

| Layer | Folder | Crates | May use |
|---|---|---|---|
| libraries | `lib/` | dspk-core, dspk-io, dspk-ops, dspk-table, dspk-pipeline, dspk-view, dspk-hub | kitchen-compute, kitchen-downloads; no other kitchen crate, no GPUI |
| families | `synapse/` | dspk-synapse, dspk-synapse-ml | the libraries, kitchen-compute |
| sorters | `synapse/sorters/` | dspk-sorter-kilosort (GPL-3.0-only), -ms5 (Apache-2.0), -si | the family |
| facade | `lib/dspk` | dspk (`dspk::ops::…`) | the layers below |
| domain | `domain/` | dspk-session | kitchen's contract and runtime; no GPUI |
| runtime | `serve/`, `engine/` | dspk-stream, dspk-engine-web | dspk's own back end until kitchen-server and kitchen-web replace it |
| live | `devices/` | dspk-device | until dspk-live takes it |
| app | `app/` | dspk-app-core, dspk-cli, dspk-live | kitchen-ui, kitchen-shell |
| plugins | `plugins/` | dspk-app-synapse, dspk-cli-sorter (GPL-3.0-only, run as a process) | the app |
| programs | `app/` | dspk-app, dspk-app-web | everything below |
| bindings | `bindings/python/` | dspk-py-core, dspk-py-synapse, dspk-py | no GPUI |
| tools | `xtask/`, `benchmarks/` | xtask, dspk-benchmarks, dspk-benchmarks-sorters | |

## Compute

Compute is the bottom layer and is kitchen-compute's: the backend choice (`DSPK_BACKEND`, the older
`DSPK_RUNTIME` still read), device lifetime, the device-memory budget, the GPU's real memory size
and the fall back to the CPU when the GPU is lost. `dspk-core` re-exports it and keeps only dspk's
kernel helpers (launch positions named for channels and samples, pointwise op codes).

## The app

The app is kitchen-shell's frame. Its views are Explore, Sorting, Curation and Analysis. Pipeline
sits in the shared corner at the right of the title bar (Ctrl/⌘+Alt+P); Code joins it when
kitchen-editor's workspace is adopted. Work that reads or writes files runs off the UI thread; only
its result crosses to it.

## What changes next

The plan is `.tasks/next/50_kitchen-shared-views.md`:

- `app/dspk-live` exists as a crate; the live code moves into it from Wednesday 2026-12-02.
- `synapse/` and the sorters become plugin packages (`plugins/synapse/`, `plugins/sorters/`).
- `domain/` gains dspk-model, dspk-formats and dspk-operations (dspk on kitchen's contract), and
  Pipeline and Code come from kitchen.
- `dspk-app-core` splits into `dspk-viewmodels` (no GPUI) and `dspk-views` (drawing only).
- dspk-stream and dspk-engine-web give way to kitchen-server and kitchen-web.
