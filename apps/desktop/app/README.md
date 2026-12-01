<p align="center">
  <img alt="neuro-kitchen" width="120" src="https://raw.githubusercontent.com/neuro-kitchen/dsp-kitchen/main/assets/logo/neuro-kitchen-logo.png">
</p>

# `dspk-app`: DSP App, the desktop workbench of dspk

A desktop app (GPUI, gpui-kit) for long multichannel recordings, with electrophysiology built in.
Four workspaces share one timeline:

- **Explore**: traces and heatmaps of every channel, drawn from min/max pyramids, so hours of
  Neuropixels data scroll smoothly. Includes epochs and a timeline of sources.
- **Pipeline**: an infinite canvas of the session's graph (sources, ops, views, writes), with
  layers, reusable recipes and a live device preview of each op.
- **Sorting**: runs a spike sorter (Kilosort4, MountainSort 5, SpyKING CIRCUS 2, …) through the
  sorter's own program (`dspk-sort-kilosort`, `-ms5`, `-si`), then shows its units, templates and channels.
- **Curation**: correlograms, ISI, templates, amplitudes, waveforms, features and the probe, as
  zoomable charts. Merge, split (lasso), label, undo and save to `.sorting.zarr`.

The app is `dspk-app-views` (any multichannel signal, on `dspk-app-api`, `-viewmodels`, `-runtime`) plus the electrophysiology plugin
`dspk-app-synapse` (feature `synapse`, on by default).

## Install

```bash
cargo install dspk-app
```

On Linux, GPUI builds against these system libraries:

```bash
sudo apt-get install libfontconfig-dev libfreetype-dev libwayland-dev libxkbcommon-dev libxkbcommon-x11-dev libx11-xcb-dev
```

Processing runs on the GPU through CubeCL (wgpu, CUDA) or on the CPU. All three runtimes are
compiled in by default (features `wgpu`, `cuda`, `cpu`).

Sorting needs the sorter programs, of the same version as the app: `dspk-sort-kilosort`
(Kilosort4, EMUsort), `dspk-sort-ms5` (MountainSort 5), `dspk-sort-si` (SpyKING CIRCUS 2,
Tridesclous 2). **Install sorters** in the Sorting workspace, or `dspk sorters install`, downloads
them from the [GitHub release](https://github.com/neuro-kitchen/dsp-kitchen/releases)
(`<program>-<target>`, SHA-256 checked). A build of your own goes next to `dspk-app`
(`~/.cargo/bin`), or `DSPK_SORT_KILOSORT_BIN` (`_MS5_`, `_SI_`) points at it.

## Run

```bash
dspk-app                                    # reopens the last recording
dspk-app recording.ap.bin                   # SpikeGLX .bin/.cbin, raw .bin + JSON .meta, Zarr
dspk-app --synthetic 5m --channels 32       # a procedural recording
dspk-app --synthetic 10s --snapshot traces.png   # one view to a PNG, no window
```

The session (sources, ops, views, epochs) is one JSON document, changed only through commands,
with undo and redo.

## Licence

MIT OR Apache-2.0. The sorters are never linked: the app runs each sorter's program as a separate
process (`dspk-sort-kilosort` is GPL-3.0).
