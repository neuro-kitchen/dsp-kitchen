# dsp-kitchen's architecture

dsp-kitchen is cut by what a crate is for, not by layer (plan 52): **packages** are libraries,
**apps** are how people use them, **tools** are programs the apps run. Where a crate sits follows
from its folder, and the folder says what it may depend on; `kitchen.toml` holds the rules and
`cargo xtask check-layers` checks them in CI next to `cargo deny`. A dependency against the rules
that still exists is listed in `kitchen.toml` with the step that removes it.

| Place | Folder | Crates | May use |
|---|---|---|---|
| hub | `packages/hub/lib/` | dspk-hub (verified downloads: catalog, cache, released programs) | nothing of the other packages |
| dspk | `packages/dspk/{lib,domain}/` | dspk-ops (base types + kernels), dspk (io, view, table: features), dspk-pipeline, dspk-stream (+ the device library) · dspk-session, dspk-core (the work on a folder with no window) | its own earlier parts; `lib/` only published crates (kitchen-compute, kitchen-contract, kitchen-table) and no GPUI |
| synapse | `packages/synapse/{lib,sorters,domain}/` | dspk-synapse, dspk-synapse-ml · dspk-sorter-kilosort (GPL-3.0-only), -ms5 (Apache-2.0), -si · dspk-electrophysiology (Curation views), dspk-sorter-cli (the sorter programs' shared main) | hub, dspk, its own earlier parts |
| python | `packages/python/bindings/` (crates), `python/dspk/` (Python code), `tests/`, `wheels/` | dspk-py-core, dspk-py-synapse, dspk-py (the `dspk` wheel; also the dspk-synapse and dspk-app wheels' sources) | dspk, synapse |
| app | `packages/app/ui/{runtime,viewmodels,api,views}` | the app core both apps are made of: dspk-app-runtime → dspk-app-viewmodels → dspk-app-api → dspk-app-views (UI libraries; widgets from kitchen-ui through `api::ui::widgets`) | hub, dspk, synapse, its own earlier parts |
| desktop | `apps/desktop/{app,web,engine-web}` | dspk-app, dspk-app-web, dspk-engine-web | the packages, its own crates |
| desktop plugins | `apps/desktop/plugins/` | dspk-app-synapse | the packages (the core's `api` among them) |
| live | `apps/live/{app,device,legacy}` | dspk-live (on the app core), dspk-live-device (dspk-device, dspk-coordinator), dspk-live-legacy | the packages, their own crates |
| cli | `apps/cli/` | dspk-cli | the packages, their own crates |
| tools | `tools/` | dspk-sort-kilosort (GPL-3.0-only), dspk-sort-ms5 (Apache-2.0), dspk-sort-si: one program per sorter family, run as a process | the packages only |
| never published | `benchmarks/`, `xtask/` | dspk-benchmarks, dspk-benchmarks-sorters, xtask | anything |

1. packages → packages: synapse sees dspk, python sees both, never the other way; inside a package
   `lib → sorters → domain → bindings`, pointing down. A package never knows an app exists.
2. apps → packages and their own crates; an app never depends on another app.
3. An app's plugin → the packages and its own app's `api/`, nothing else of the app.
4. tools → packages only: they are programs, never linked into an app.

## Compute

Compute is the bottom layer and is kitchen-compute's: the backend choice (`DSPK_BACKEND`, the older
`DSPK_RUNTIME` still read), device lifetime, the device-memory budget, the GPU's real memory size
and the fall back to the CPU when the GPU is lost. `dspk-ops::base` re-exports it and keeps only dspk's
kernel helpers (launch positions named for channels and samples, pointwise op codes).

## The app

The app is kitchen-shell's frame. Its views are Explore, Sorting, Curation and Analysis. Pipeline
sits in the shared corner at the right of the title bar (Ctrl/⌘+Alt+P); Code joins it when
kitchen-editor's workspace is adopted. Work that reads or writes files runs off the UI thread; only
its result crosses to it.

## Synapse

`dspk-synapse` has one module per stage of spike sorting: `types` (spikes, snippets, templates,
sortings, the stage traits), `detection`, `extraction`, `features`, `spatial`, `clustering`,
`matching`, `templates`, `metrics`, `curation`; then `io` (recordings and sortings on disk),
`probe`, `emg` and `sorter` (the contract every sorter crate implements: `Sorter`, with its
parameters' JSON Schema). A method that needs no probe, unit or sorting is dspk-ops' and synapse
re-exports it. The sorter crates hold only their own algorithms; their programs (`tools/sorter-*`)
are `dspk-sorter-cli`'s `main` over their `Sorter`s.

## What changes next

The plan is `.tasks/next/52_projects-layout.md` (done in v0.0.14: the package split, dspk-hub,
neuro-io formats, one program per sorter family). Next: the live app on kitchen's runtime
(`dspk`'s `stream` gives way to it), then lucem, garnish and the neuro-convert app.
