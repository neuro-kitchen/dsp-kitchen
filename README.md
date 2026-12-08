<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/neuro-kitchen/dsp-kitchen/main/assets/logo/neuro-kitchen-lockup-on-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/neuro-kitchen/dsp-kitchen/main/assets/logo/neuro-kitchen-lockup-on-light.svg">
    <img alt="neuro-kitchen" width="360" src="https://raw.githubusercontent.com/neuro-kitchen/dsp-kitchen/main/assets/logo/neuro-kitchen-lockup-on-light.svg">
  </picture>
</p>

# dsp-kitchen

[![crates.io](https://img.shields.io/crates/v/dspk.svg)](https://crates.io/crates/dspk)
[![PyPI](https://img.shields.io/pypi/v/dspk.svg)](https://pypi.org/project/dspk/)
[![docs.rs](https://img.shields.io/docsrs/dspk)](https://docs.rs/dspk)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
[![CI](https://github.com/neuro-kitchen/dsp-kitchen/actions/workflows/ci.yml/badge.svg)](https://github.com/neuro-kitchen/dsp-kitchen/actions/workflows/ci.yml)
[![Discord](https://img.shields.io/badge/Discord-join-5865F2?logo=discord&logoColor=white)](https://discord.gg/BSNxQrhVJ8)

Multi-channel signal processing and spike sorting on any GPU (wgpu: Vulkan, Metal, DirectX 12;
CUDA; ROCm / HIP) or the CPU, written once in [CubeCL](https://github.com/tracel-ai/cubecl) with the
device chosen at run time. One engine behind a desktop app, a web app, a command line, Python and Rust.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/neuro-kitchen/dsp-kitchen/main/assets/img/dsp-app_main-darkmode.png">
  <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/neuro-kitchen/dsp-kitchen/main/assets/img/dsp-app_main-lightmode.png">
  <img alt="dspk-app: 385 channels of a Neuropixels recording as traces and a heatmap, with the channel list, view settings and timeline" src="https://raw.githubusercontent.com/neuro-kitchen/dsp-kitchen/main/assets/img/dsp-app_main-darkmode.png">
</picture>

> [!WARNING]
> **Early development (0.0.x).** APIs change between releases.

## What you can do

| | |
|---|---|
| Open recordings of any size: raw binary, Zarr, NWB, SpikeGLX and mtscomp | [Recordings](https://neuro-kitchen.github.io/dsp-kitchen/learn/python/recordings/) |
| Filter, re-reference, resample and whiten on the device: IIR, FIR, median, CAR/CMR, notch, `resample_poly` | [Operations](https://neuro-kitchen.github.io/dsp-kitchen/operations/) |
| Chain operations as a pipeline that stays on the device, in code or as a JSON/TOML spec | [Pipelines](https://neuro-kitchen.github.io/dsp-kitchen/operations/pipelines/) |
| Sort spikes with Kilosort4, EMUsort, MountainSort 5, SpyKING CIRCUS 2 or Tridesclous 2, and curate the units | [Synapse](https://neuro-kitchen.github.io/dsp-kitchen/plugins/synapse/) |
| Look at a recording from a laptop while a server computes | [Deploy](https://neuro-kitchen.github.io/dsp-kitchen/deploy/) |
| Write your own operations in Python or Rust | [Extend](https://neuro-kitchen.github.io/dsp-kitchen/extend/) |

Results are checked against scipy and the upstream sorters: [Validation](https://neuro-kitchen.github.io/dsp-kitchen/validation/).

## Get the app

Every part shares one version, 0.0.16.

| You want | Get it |
|---|---|
| Desktop app | `pip install "dspk[app]"`, then `dspk app` (or `dspk.app.open("recording.bin")`); or `cargo install --git https://github.com/neuro-kitchen/dsp-kitchen --tag v0.0.16 dspk-app` |
| Web app, standalone | Open <https://neuro-kitchen.github.io/dsp-kitchen/viewer/>: the recordings you pick, processed on your GPU through WebGPU, nothing installed |
| Web app, served | `pip install "dspk[web]"`, then `dspk web`; or `podman run … ghcr.io/neuro-kitchen/dspk:0.0.16`: your recordings and the web app, computed on the server's GPU ([how](https://neuro-kitchen.github.io/dsp-kitchen/deploy/image/)) |
| Command line | `cargo install --git https://github.com/neuro-kitchen/dsp-kitchen --tag v0.0.16 dspk-cli` (`pip install dspk` gives `dspk sorters`, `autotune` and `app`) |
| Python | `pip install dspk`; `"dspk[synapse]"` adds electrophysiology, `"dspk[web]"` the web app, `"dspk[all]"` everything |
| Rust | `cargo add dspk@0.0.16` (also `dspk-ops`, `dspk-synapse`, `dspk-synapse-ml`, `dspk-hub`) |
| Spike sorters | `dspk sorters install`: one program per sorter family, SHA-256 checked |

Wheels: CPython 3.10+ on Linux x86_64, Windows x64 and macOS arm64. Details:
[Install](https://neuro-kitchen.github.io/dsp-kitchen/learn/get-started/install/).

## Quick start

Python, from `packages/python/tests/test_pipeline.py`:

```python
import numpy as np
from dspk.ops import Pipeline, stage

data = np.random.default_rng(11).standard_normal((6, 12_000)).astype(np.float32)  # (channels, samples)
pipe = Pipeline([stage.scale(0.5), stage.car(), stage.iir("highpass", 300.0, mode="forward")], 30_000.0)
out = pipe.process(data)                       # same shape, computed on the GPU
```

Rust, from [First filter](https://neuro-kitchen.github.io/dsp-kitchen/learn/get-started/first-filter/) (compiled as a test in
`packages/dspk/lib/dspk/tests/doc_snippets.rs`):

```rust
use dspk::core::compute::ComputeTarget;
use dspk::ops::core::buffer;
use dspk::ops::{Stage, StageChain};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let client = ComputeTarget::from_env()?.client()?;
    let (channels, samples, fs) = (4, 30_000, 30_000.0);
    let x = vec![0.0_f32; channels * samples];

    let mut pipeline = StageChain::new();
    pipeline.add(Stage::highpass(300.0));
    pipeline.validate(fs)?;

    let input = buffer::upload(&client, &x);
    let output = pipeline.execute::<f32>(&client, &input, channels, samples, fs)?;
    let y: Vec<f32> = buffer::download(&client, output);
    assert_eq!(y.len(), x.len());
    Ok(())
}
```

## Runtimes

Runtimes are crate features; the device is picked at run time with `dspk::core::ComputeTarget`
(or the `DSPK_RUNTIME` environment variable) among those compiled in.

```toml
[dependencies]
dspk = "0.0.16"                                                                  # wgpu, cuda and cpu (default)
# dspk = { version = "0.0.16", default-features = false, features = ["wgpu", "zarr"] }  # wgpu only
```

| Feature | Runtime | Tested |
|---|---|---|
| `wgpu` (default) | WebGPU: Vulkan, Metal, DirectX 12 | NVIDIA RTX 2070 Max-Q, Intel UHD 630 (Vulkan) |
| `cuda` (default) | NVIDIA CUDA | NVIDIA RTX 2070 Max-Q |
| `cpu` (default) | CubeCL CPU runtime (MLIR / LLVM) | x86-64 |
| `hip` | AMD ROCm / HIP | compiles; **untested** (no AMD GPU available) |

CUDA and HIP are loaded at run time, so building with them needs no toolkit installed. The CPU
runtime downloads a prebuilt LLVM on its first build (cached in `~/.local/share/tracel`); leave it
out with `default-features = false` for a lighter build.

**Device size limit.** Kernels index with 32-bit integers (WebGPU has no 64-bit integers, and one
kernel source serves every runtime): one window or batch on the device holds at most 2³² − 1
values (e.g. 384 channels × 11.1 million samples). Larger requests are refused with an error.

## Kernel and autotune cache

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
> the process exit. Calling `dspk::core::compute::shutdown_devices` yourself can still hit it; so can
> code that opens devices through CubeCL directly. `DSPK_KERNEL_CACHE=0` avoids it at the cost of
> compiling kernels in every process.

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

## Links

| | |
|---|---|
| Guide | <https://neuro-kitchen.github.io/dsp-kitchen/> |
| Python API | [neuro-kitchen.github.io/dsp-kitchen/reference/python/](https://neuro-kitchen.github.io/dsp-kitchen/reference/python/) |
| Rust API | [docs.rs/dspk](https://docs.rs/dspk), [dspk-ops](https://docs.rs/dspk-ops), [dspk-synapse](https://docs.rs/dspk-synapse), [dspk-synapse-ml](https://docs.rs/dspk-synapse-ml), [dspk-hub](https://docs.rs/dspk-hub) |
| Crates and folders | [Organization](https://neuro-kitchen.github.io/dsp-kitchen/reference/organization/) |
| Examples | [playground/](playground/README.md), [benchmarks/](benchmarks/README.md) |
| Built on | [kitchen](https://github.com/neuro-kitchen/kitchen) 0.0.16 |
| Changelog | [CHANGELOG.md](CHANGELOG.md) |
| Discord | <https://discord.gg/BSNxQrhVJ8> |
| Contributing | [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md) |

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
