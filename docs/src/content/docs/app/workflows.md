---
title: Filter and inspect a recording
description: "From opening a file to a processed copy, in the app."
sidebar:
  order: 5
---

![A recording open in Explore, showing two channels as traces](/dsp-kitchen/img/app/02_recording-open.png)

This takes a recording from raw to a processed file.

1. **Open it.** File → Open file… or Open project… (SpikeGLX, raw `.bin` + `.meta`, NWB Zarr and more). The first
   open of a long file builds its pyramid in the background; you can scroll meanwhile. A SpikeGLX or raw
   `.bin` opens as it is, and Explore offers to make an NWB Zarr copy (`rec.ap.bin` →
   `rec.ap.nwb.zarr`): faster to read and a standard file, with the original left as it is.
   **Convert…** asks where the copy goes: beside the recording, or another folder you choose. **Not now** asks again next time; **Keep as it is** stops asking for that recording. Once
   converted, the copy opens, and opening the original offers **Open the copy**.
2. **Find what you need.** In Explore, zoom out with Ctrl+wheel, and use a heatmap to see all channels.
   Double-click it to bring a channel up as traces.
3. **Clean it.** Click the view, then in the Inspector use **Add op** under processing. A common start
   for extracellular data is **Filter → IIR → Spikes · band-pass 300–6000 Hz**, then **Reference → CMR**.
4. **Compare.** Turn an op off to see the signal without it.
5. **Keep it.** In the Inspector, **Write processed recording** saves the chain to a float32 Zarr file in
   the project's `results/`, with its spec beside it, so the file says how it was made. It is listed in
   `project.dspk.json` with the recording it came from ([Sessions](/dsp-kitchen/learn/concepts/sessions/)).

## Run the same thing outside the app

The operations of a view are [pipeline spec](/dsp-kitchen/reference/schemas/pipeline/) nodes. So what
you tuned here also runs from `dspk run` or `dspk.pipeline.run`, on a whole folder of recordings.

## See the graph

Open the **Pipeline** workspace: your view is a chain on the canvas. From here you can branch it,
write several outputs, or make the chain a [recipe](/dsp-kitchen/app/pipeline/#recipes).
