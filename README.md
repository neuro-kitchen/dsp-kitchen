<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/neuro-kitchen/dsp-kitchen/main/assets/logo/neuro-kitchen-lockup-on-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/neuro-kitchen/dsp-kitchen/main/assets/logo/neuro-kitchen-lockup-on-light.svg">
    <img alt="neuro-kitchen" width="360" src="https://raw.githubusercontent.com/neuro-kitchen/dsp-kitchen/main/assets/logo/neuro-kitchen-lockup-on-light.svg">
  </picture>
</p>

# dspk

[![Discord](https://img.shields.io/badge/Discord-join%20the%20chat-5865F2?logo=discord&logoColor=white)](https://discord.gg/BSNxQrhVJ8)

> [!WARNING]
> **Early development (0.0.x).** APIs change between releases.

**[Documentation](https://neuro-kitchen.github.io/dsp-kitchen/)** · [Python API](https://neuro-kitchen.github.io/dsp-kitchen/reference/python/) · [Rust API](https://docs.rs/dspk) · [Changelog](https://neuro-kitchen.github.io/dsp-kitchen/changelog/)

Multi-channel signal processing written once in [CubeCL](https://github.com/tracel-ai/cubecl) and
run on any GPU (wgpu: Vulkan, Metal, DirectX 12; CUDA; ROCm / HIP) or the CPU, with the device
chosen at run time. Processing stages keep data on the device between them, so a recording
crosses disk → RAM → device memory as few times as possible.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/neuro-kitchen/dsp-kitchen/main/assets/img/dsp-app_main-darkmode.png">
  <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/neuro-kitchen/dsp-kitchen/main/assets/img/dsp-app_main-lightmode.png">
  <img alt="dspk-app: 385 channels of a Neuropixels recording as traces and a heatmap, with the channel list, view settings and timeline" src="https://raw.githubusercontent.com/neuro-kitchen/dsp-kitchen/main/assets/img/dsp-app_main-darkmode.png">
</picture>

*`dspk-app` (desktop workbench, `cargo install dspk-app`): a Neuropixels recording (385 channels, 30 kHz)
drawn from min/max pyramids built by `dspk`'s `view`.*

## Crates and folders

| Folder | Package | What it is | Published |
|---|---|---|---|
| `packages/hub/lib/` | `dspk-hub` | Verified downloads: the model and data catalog, the cache, released programs (the sorter programs' installer) | crates.io |
| `packages/dspk/lib/` | `dspk` | The stable parts, a feature each: `io` (raw binary, Zarr, format detection, chunk cache), `view` (min/max envelopes and pyramids), `table` | crates.io |
| | `dspk-pipeline` | Pipelines as data (JSON / TOML specs): plan, many inputs, merges, provenance | crates.io |
| | `dspk-stream` | Network sessions for continuous signals (QUIC + TLS, WebTransport, protobuf); with `live`, a device next to a sensor | crates.io |
| | `dspk-ops` | The base types (recordings, buffers, exact time and sample rates, windows, compute targets) and the operations: filters, resampling, spatial operators, linear algebra, statistics, peaks, device pipelines | crates.io |
| `packages/dspk/domain/` | `dspk-session` | The session document: what the app, an agent or a headless run edits | with the app |
| `packages/synapse/lib/` | `dspk-synapse` | Electrophysiology, one module per stage: detection, extraction, features, spatial, clustering, matching, templates, metrics, curation; NWB, SpikeGLX, mtscomp and sorting files; probes; HD-EMG; the sorter contract | crates.io |
| `packages/synapse/domain/` | `dspk-electrophysiology` | The Curation views and the unit table, for the app | with the app |
| | `dspk-sorter-cli` | What every sorter program shares: the sorter protocol, flags from each sorter's JSON Schema | with the programs |
| `packages/synapse/lib/` | `dspk-synapse-ml` | Pretrained models (DARTsort, SpikeNet2, UnitRefine) and their runtime | crates.io |
| `packages/synapse/sorters/` | `dspk-sorter-kilosort` | Kilosort4 and EMUsort (features `ks4`, `emusort`; GPL-3.0) | crates.io |
| | `dspk-sorter-ms5` | MountainSort 5, with isosplit6 (Apache-2.0) | crates.io |
| | `dspk-sorter-si` | SpikeInterface's SpyKING CIRCUS 2 and Tridesclous 2 (features `sc2`, `tdc2`) | crates.io |
| `packages/python/` | `dspk-py` | The Python package `dspk` (and the dspk-synapse, dspk-app wheels) | PyPI |
| | `dspk-py-core`, `dspk-py-synapse` | dspk's and synapse's Python bindings, in `bindings/` | |
| `apps/desktop/` | `dspk-app` | Desktop workbench: Explore, Pipeline, Sorting, Curation ([README](apps/desktop/app/README.md)) | with the app |
| | `dspk-app-views` | The app's frame, screens and commands | with the app |
| | `dspk-app-api` | What a plugin of the app may use: the plugin contract, the store, the UI kit | with the app |
| | `dspk-app-viewmodels` | The store and one view-model per screen; no drawing | with the app |
| | `dspk-app-runtime` | The platform, servers and jobs, work pool, the sources plugins register | with the app |
| | `dspk-app-web`, `dspk-engine-web` | The app in a browser tab and its engine worker (WebAssembly) | GitHub Pages |
| `apps/desktop/plugins/` | `dspk-app-synapse` | The app's electrophysiology plugin: probes, sortings, Sorting and Curation | with the app |
| `apps/live/` | `dspk-live` | The live app: devices, streaming, director and viewers; the `dspk-device` program | GitHub release |
| `apps/cli/` | `dspk-cli` | The `dspk` command line: `dspk run`, `dspk sort`, `dspk doctor`, … | built from source |
| `tools/` | `dspk-sort-kilosort`, `dspk-sort-ms5`, `dspk-sort-si` | One program per sorter family, each under its upstream's licence, run by `dspk sort` | GitHub release |
| `playground/` | | Worked examples as `# %%` cells and pipeline specs ([README](playground/README.md)) | |
| `benchmarks/` | | Timings and validations against scipy and other sorters ([README](benchmarks/README.md)) | |

Every crate builds with wgpu, CUDA and the CPU runtime by default. Development and tests use one
profile:

```bash
cargo build --workspace --profile validate
cargo test  --workspace --exclude dspk-app --exclude dspk-py --profile validate
```

Each kernel is tested on every runtime compiled in (`DSPK_TEST_RUNTIMES=cuda` limits a run to one).
Timings against scipy and kernel benchmarks: [benchmarks](benchmarks/README.md).

## Runtimes

Runtimes are crate features; the device is picked at run time with `dspk::core::ComputeTarget`
(or the `DSPK_RUNTIME` environment variable) among those compiled in.

```toml
[dependencies]
dspk = "0.0.15"                                                                  # wgpu, cuda and cpu (default)
# dspk = { version = "0.0.15", default-features = false, features = ["wgpu", "zarr"] }  # wgpu only
```

| Feature | Runtime | Tested |
|---|---|---|
| `wgpu` (default) | WebGPU: Vulkan, Metal, DirectX 12 | NVIDIA RTX 2070 Max-Q, Intel UHD 630 (Vulkan) |
| `cuda` (default) | NVIDIA CUDA | NVIDIA RTX 2070 Max-Q |
| `cpu` (default) | CubeCL CPU runtime (MLIR / LLVM) | x86-64 |
| `hip` | AMD ROCm / HIP | compiles; **untested** (no AMD GPU available) |

CUDA and HIP are loaded at run time, so building with them needs no toolkit installed. The CPU
runtime downloads a prebuilt LLVM on its first build (cached in `~/.local/share/tracel`); leave it
out with `default-features = false` for a lighter build. All three are the default because the
library, its tests, the CLI and the Python package are built and tested together that way.

### Performance

Device time of one recording-sized block (384 channels × 60 000 samples, float32: 2 s of
Neuropixels at 30 kHz), data already on the device, autotuned kernel; RTX 2070 Max-Q and an
i7-9750H (6 cores, 12 threads) through CubeCL's CPU runtime:

| Operation | CUDA | wgpu (Vulkan) | CPU runtime |
|---|---|---|---|
| IIR band-pass, 5th order, forward | 5.3 ms | 12.3 ms | 39 ms |
| FIR, 63 taps, causal | 3.1 ms | 6.4 ms | 33 ms |
| Running median, width 9 | 0.59 ms | 0.69 ms | 20 ms |
| Common median reference | 10.3 ms | 16.5 ms | 239 ms |
| Common average reference | 1.0 ms | 1.2 ms | 11 ms |
| `resample_poly` 1 / 3 | 1.4 ms | 1.7 ms | 16 ms |

Where a kernel has several exact implementations (direct, shared-memory tiles, sorting networks,
vectors of 2–16 values per unit that the CPU runtime turns into SIMD), the autotuner times them
on the device and keeps the fastest. The vector versions are bit-identical to the scalar ones;
other alternatives (FIR tiles, IIR time blocks) agree to rounding;
`dspk_core::compute::pin_tuned_choices` fixes the IIR block split and the matrix-multiply choice for
runs that must reproduce bit for bit. Reproduce with
`cargo test -p dspk-benchmarks --profile validate --test bench -- --ignored --nocapture bench_kernels::` (and
`bench_vector` for every choice); timings against scipy from Python are in
[benchmarks](benchmarks/README.md).

### Kernel and autotune cache

Autotune decisions and compiled kernels are cached across processes: the first run on a device
tunes and compiles, later runs start in about a second. The cache is one SQLite database,
`default.db` (with its `-wal` / `-tshm` journal files), in CubeCL's folder of the user cache
directory:

| OS | Location |
|---|---|
| Linux, macOS | `$XDG_CACHE_HOME/cubecl/`, by default `~/.cache/cubecl/` |
| Windows | `%LOCALAPPDATA%\cubecl\` |
| No user directory (no `HOME`, minimal containers) | the temporary directory, `cubecl/` |

- `DSPK_CACHE_DIR=/some/dir` puts it in that directory instead (shared machines, CI caches,
  read-only home directories).
- `DSPK_KERNEL_CACHE=0` turns the compiled-kernel cache off; autotune decisions still persist.
- Deleting the folder is safe: the next run tunes and compiles again. It grows with every runtime,
  device and kernel variant used (about 130 MB after the full test suite on wgpu, CUDA and CPU).
- A `cubecl.toml` in the working directory, or CubeCL's own environment variables, still apply.
- Code that opens a device through CubeCL directly instead of dspk gets CubeCL's default:
  `target/environment/` of the nearest Cargo project, or the user cache directory outside one.

> [!NOTE]
> **Abort at exit (upstream, worked around).** CubeCL drops its kernel-cache database (turso) while
> a device thread ends, which can abort a process after its work: `fatal runtime error: thread
> local panicked on drop, aborting` (exit code 134;
> [tracel-ai/cubecl#1981](https://github.com/tracel-ai/cubecl/issues/1981)). dspk avoids it by ending
> only wgpu devices at exit (their Vulkan drivers need it) and leaving CUDA and CPU device threads to
> the process exit. Calling `dspk_core::compute::shutdown_devices` yourself can still hit it; so can
> code that opens devices through CubeCL directly. `DSPK_KERNEL_CACHE=0` avoids it at the cost of
> compiling kernels in every process.

## Python

```bash
pip install dspk
```

```python
import dspk
from dspk.ops import Pipeline, stage

dspk.runtime.available()                      # e.g. ['wgpu', 'cuda', 'cpu']
pipe = Pipeline([stage.car(), stage.iir("bandpass", (300, 6000), mode="forward")],
                sample_rate=30_000, stream=True)
out = pipe.process(chunk)                     # (channels, samples) in, same shape out, on the GPU
```

Wheels for Linux x86_64 and Windows x64 (wgpu, CUDA, CPU runtime) and macOS arm64 (wgpu, CPU);
CPython ≥ 3.10. See [packages/python](packages/python/README.md).

**Device size limit.** Kernels index with 32-bit integers (WebGPU has no 64-bit integers, and one
kernel source serves every runtime): one window or batch on the device holds at most 2³² − 1
values (e.g. 384 channels × 11.1 million samples). Larger requests are refused with an error.

## Spike sorting

Kilosort4, EMUsort, MountainSort 5, SpyKING CIRCUS 2 and Tridesclous 2 run on the GPU (or the CPU)
in three separate programs, one per sorter family, released with each version:

| Program | Sorters | Licence |
|---|---|---|
| `dspk-sort-kilosort` | Kilosort4, EMUsort | GPL-3.0-only |
| `dspk-sort-ms5` | MountainSort 5 | Apache-2.0 |
| `dspk-sort-si` | SpyKING CIRCUS 2, Tridesclous 2 | MIT OR Apache-2.0 |

The `dspk` command line runs the program of the sorter asked for, as its own process:

```bash
dspk sorters install                                   # this version's programs, SHA-256 checked
dspk sort kilosort4 recording.bin -o sorted --format phy
dspk sort kilosort4 --help                             # every setting and its default
dspk-sort-kilosort licenses                            # the licences that travel with a program
```

A sorter's settings are flags made from its parameters (nested groups joined:
`--drift-nblocks`; `none` empties an option; lists are comma-separated); `<program> describe`
prints them as JSON, with the sorter's JSON Schema and defaults.

The programs are installed in the user data folder (`~/.local/share/dspk/sorters/<version>/` on
Linux, `~/Library/Application Support/dspk/…` on macOS, `%LOCALAPPDATA%\dspk\…` on Windows;
`DSPK_DATA_DIR` moves it; `DSPK_SORT_KILOSORT_BIN`, `DSPK_SORT_MS5_BIN`, `DSPK_SORT_SI_BIN` name
another build; `DSPK_SORTERS_RELEASE_URL` another release). A source build finds the programs built
next to `dspk` (`cargo build -p dspk-sort-kilosort -p dspk-sort-ms5 -p dspk-sort-si`).

## License

MIT OR Apache-2.0, at your option ([LICENSE-MIT](LICENSE-MIT), [LICENSE-APACHE](LICENSE-APACHE)):
the published crates, the `dspk` command line and the Python package.

The sorters follow their upstreams' licences:

| Crate | Licence | Why |
|---|---|---|
| `dspk-sorter-kilosort` (Kilosort4, EMUsort) | GPL-3.0-only | Kilosort4 and EMUsort are GPL-3.0 |
| `dspk-sorter-ms5` (MountainSort 5) | Apache-2.0 | MountainSort 5 and isosplit6 are Apache-2.0 |
| `dspk-sorter-si` (SpyKING CIRCUS 2, Tridesclous 2) | MIT OR Apache-2.0 (+ SpikeInterface's MIT notice) | ported from SpikeInterface (MIT) |
| `dspk-synapse` | MIT OR Apache-2.0 (+ SpikeInterface's MIT notice) | SpikeInterface components |
| `dspk-sort-kilosort` (the program) | GPL-3.0-only | contains `dspk-sorter-kilosort` |
| `dspk-sort-ms5`, `dspk-sort-si` | Apache-2.0; MIT OR Apache-2.0 | their sorter crates' |

Each sorter crate carries its upstream licence and a `NOTICE.md`. Nothing MIT / Apache-licensed
links `dspk-sorter-kilosort`: `dspk sort` runs `dspk-sort-kilosort` as a separate program, whose
source is this repository at the version's tag.
