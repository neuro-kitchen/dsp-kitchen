---
title: App
description: "The desktop app: look at recordings and build pipelines without writing code."
sidebar:
  order: 0
---

`dspk-app` is a desktop workbench for long multi-channel recordings. It draws hours of signal from
[pyramids](/dsp-kitchen/learn/concepts/pyramids/), and previews processing live on your GPU.

![dspk-app showing 385 channels of a Neuropixels recording as traces and a heatmap](/dsp-kitchen/img/dsp-app_main-darkmode.png)

Install it with `pip install "dspk[app]"` and run `dspk app`, or see [Install](/dsp-kitchen/learn/get-started/install/) (a source build on Linux needs [a few system libraries](/dsp-kitchen/learn/get-started/install/#the-desktop-app-on-linux)).

## Workspaces

The views along the top share one session and one timeline. Pipeline and Code sit apart, in the
corner at the right of the title bar (Ctrl/⌘+Alt+P, Ctrl/⌘+Alt+C): they are kitchen's, the same in
every kitchen app.

| View | What it's for |
|---|---|
| [Explore](/dsp-kitchen/app/explore/) | Look at the recording: traces, heatmaps, channels, timeline |
| Spike sorting | Two modes (Synapse plugin): [Sort](/dsp-kitchen/plugins/synapse/learn/sorting-in-the-app/) runs the installed sorters and compares their runs; [Curate](/dsp-kitchen/plugins/synapse/learn/curation/) judges a run's units: label, merge, split |
| Analysis | Signals and units aligned to events (averages, rasters, PETHs), and what this session made |
| [Pipeline](/dsp-kitchen/app/pipeline/) | The processing graph: recordings, operations, views and writes on a canvas |
| [Code](/dsp-kitchen/app/code/) | Your Python and Rust scripts; a script marked `@dspk.op` is a pipeline step |

![The start screen, with Open file, Open folder and Synthetic recording](/dsp-kitchen/img/app/00_main-dark.png)

## Start here

Every workspace works on the open recording: until one is open, each shows the start screen
(Open file, Open project, the recent recordings). The Code dock works without one.

1. **File → Open file…** (Ctrl+O) for a `.bin` or `.cbin`, **Open project…** (Ctrl+Shift+O) for a project or a Zarr recording (`.zarr`, `.nwb.zarr`), or **Synthetic recording** to try it with no data.
2. Follow [Filter and inspect a recording](/dsp-kitchen/app/workflows/).

Press **F1** at any time for the [keyboard and mouse list](/dsp-kitchen/app/keyboard/), and **Ctrl+K**
for the command palette: any action, view, operation or recipe by name.
