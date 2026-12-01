# dsp-kitchen's architecture

dsp-kitchen is cut by what a crate is for, not by layer (plan 52): **packages** are libraries,
**apps** are how people use them, **tools** are programs the apps run. Where a crate sits follows
from its folder, and the folder says what it may depend on; `kitchen.toml` holds the rules and
`cargo xtask check-layers` checks them in CI next to `cargo deny`. A dependency against the rules
that still exists is listed in `kitchen.toml` with the step that removes it.

| Place | Folder | Crates | May use |
|---|---|---|---|
| dspk | `packages/dspk/{lib,domain,python}/` | dspk, dspk-core, -io, -ops, -table, -pipeline, -view, -hub, -stream, -device · dspk-session · dspk-py-core | its own earlier parts; `lib/` only published crates (kitchen-compute, kitchen-contract, kitchen-table) and no GPUI |
| synapse | `packages/synapse/{lib,sorters,domain,python}/` | dspk-synapse, dspk-synapse-ml · dspk-sorter-kilosort (GPL-3.0-only), -ms5 (Apache-2.0), -si · dspk-py-synapse | dspk, its own earlier parts |
| desktop | `apps/desktop/` | dspk-app-core, dspk-app, dspk-app-web, dspk-engine-web | the packages, its own crates |
| desktop plugins | `apps/desktop/plugins/` | dspk-app-synapse | the packages and the desktop's `api/` only |
| live, cli, python | `apps/live/`, `apps/cli/`, `apps/python/` | dspk-live, dspk-cli, dspk-py | the packages, their own crates |
| tools | `tools/` | dspk-cli-sorter (GPL-3.0-only, run as a process) | the packages only |
| never published | `benches/`, `xtask/` | dspk-benchmarks, dspk-benchmarks-sorters, xtask | anything |

1. packages → packages: synapse sees dspk, never the other way; inside a package `lib → sorters →
   domain → python`, pointing down. A package never knows an app exists.
2. apps → packages and their own crates; an app never depends on another app.
3. An app's plugin → the packages and its own app's `api/`, nothing else of the app.
4. tools → packages only: they are programs, never linked into an app.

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

The plan is `.tasks/next/52_projects-layout.md`:

- `dspk-app-core` is cut into `apps/desktop/{api,viewmodels,views,runtime,web}`; the synapse plugin
  uses `api/` only.
- The dspk crates fold into `dspk` (features `io`, `pipeline`, `view`, `live`) and `dspk-ops`;
  synapse's into `dspk-synapse`, `dspk-synapse-ops` and `dspk-synapse-ml`.
- Formats move to neuro-io, tables to kitchen-table, generic event and clustering ops to `dspk-ops`.
- dspk-stream gives way to kitchen's runtime and `dspk`'s `live` feature; one program per sorter
  in `tools/`, on the sorter protocol.
