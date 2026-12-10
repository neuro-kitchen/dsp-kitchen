---
title: Sessions
description: "The session document: everything the app remembers about your work."
sidebar:
  order: 5
---

Everything you do in the [app](/dsp-kitchen/app/) lives in one JSON document, the *session*: which
recordings are open, the processing graph, views, epochs and recipes. The app redraws from this
document and writes it back as you work.

Because it's a plain file, you can read it, keep it with your data, and edit it while the app is
open: the app watches the file and picks up the change.

A recording's folder is its project. Opening a recording opens the project's session, creating it
the first time:

```text
recordings/            the project: the recording's folder
  rec.ap.bin           the recording: never written
  rec.ap.dspk.zarr     what dspk derives (epochs, event sets, notes)
  rec.ap.nwb.zarr      its NWB Zarr copy, if you converted it
  project.dspk.json    the project file: the recording and everything made from it
  .dspk/
    session.json       this page's document
    presets/           sorter presets saved in this project
    cache/             what can be made again (pyramids, indexes, video proxies)
    .gitignore         keeps the cache out of git
  results/             sortings, runs and Write outputs
```

`project.dspk.json` lists every result with what it was made from, by which version, and when
(sortings when a sort finishes, Write outputs when written, the derived store, and an NWB Zarr
copy of the recording when you accept the convert offer). Paths in it are
relative to the folder, so the folder moves as one. Opening `project.dspk.json` (File › Open)
opens its recording, and Curation lists the sortings it names, wherever they are kept.

Epochs are saved after every change. In an NWB Zarr copy dspk made, they go into the file itself, as
NWB's `/intervals/epochs` table (columns `label`, `kind`, `notes`), so other NWB tools see them.
Anywhere else they go in `<rec>.dspk.zarr`: a recording you brought is never written.

Every recording in that folder shares the session, and the Pipeline shows the chains of the
recording that is open. A recording in another folder opens that folder's session. A
`session.json` beside the recording, from an earlier version, moves into `.dspk/` once. If the app
cannot write in the folder, the session goes in the recording's cache folder instead. Until
a recording is opened, the app uses `~/.config/dspk-app/current-session.json` (on Linux).

| Part | What it holds |
|---|---|
| `graph` | The Pipeline canvas: sources, operations, views, writes |
| `views` | Each view: its recording, its operations, how it is drawn, what plugins linked to it |
| `recipes` | Reusable groups of operations the graph uses |
| `epochs` | Marked spans of the recordings |
| `placements` | Where recordings sit on the session's time |

The field-by-field description is in the
[session document reference](/dsp-kitchen/reference/schemas/session/).

A view's operations are the same nodes as a [pipeline spec](/dsp-kitchen/reference/schemas/pipeline/),
so what you tune in the app is what a run does.
