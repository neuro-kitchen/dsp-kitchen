---
title: Agents
description: "Let an agent process, sort and curate the recordings of a folder, with no window open."
sidebar:
  order: 7
---

`dspk mcp` gives an agent one folder of recordings and sortings as tools, over
[MCP](https://modelcontextprotocol.io). It needs no window and no server: the agent's program starts
it and talks to it over stdin and stdout.

## Add it to an agent

Claude Code:

```sh
claude mcp add dspk -- dspk mcp /data/mouse1
```

Any other client takes the command in its settings:

```json
{ "mcpServers": { "dspk": { "command": "dspk", "args": ["mcp", "/data/mouse1", "--by", "Ana"] } } }
```

`--by` is the name its edits are recorded under; without it, this computer's user. In an open app that
agents may join, they are recorded under the app's person.

## What it can do

| Tools | For |
|---|---|
| `sources`, `source_describe` | The recordings and sortings of the folder; a recording's signals, channels, rate and length |
| `doc_open`, `doc_get`, `docs`, `doc_close` | Open a project's session (kind `session`, the path of its folder, `.`) or a sorting's curation (kind `curation`, the path of its `.sorting.zarr`) |
| `session_edit` | Open recordings as views, add and set the steps each applies, mark epochs, link a sorting |
| `ops`, `run` | The operations with their parameters and ranges; one of them on a recording |
| `session_write`, `recording_convert` | Write views to `results/`; copy a recording to NWB Zarr |
| `session_updates`, `session_compare_version` | The steps whose operation has a newer version; how much it would change a part of the recording. The edit `take_version` takes it |
| `sorting_sorters`, `sorting_start` | The sorters installed and their parameters; sort a view |
| `sorting_list`, `sorting_compare` | The sortings and what each was made from; which units of two of them agree |
| `run_watch`, `run_cancel` | Follow or stop a run, a sort and a write too |
| `curation_units`, `curation_unit` | The unit table, and one unit: its numbers, its channels, the units most like it |
| `curation_edit` | Label, merge, split, unmerge. The edits of one call are applied together, or none of them |
| `doc_undo`, `doc_redo`, `doc_save`, `doc_discard` | Take an edit call back, put it again, write the curation, throw away what was not saved |
| `curation_views`, `curation_channel`, `curation_split` | Waveforms and features read from the recording, as numbers; the spikes inside a lasso |
| `curation_files`, `methods` | The files of a sorting; every call with its whole JSON Schema |

A step, for example, is `session_edit` with
`{"doc": "doc-...", "edits": [{"command": "add_step", "view": "v1", "op": "iir", "params": {"low_hz": 300, "high_hz": 6000}}]}`.
A value out of range is refused with what is allowed. A merge is `curation_edit` with
`{"doc": "doc-...", "edits": [{"op": "merge", "units": [4, 7]}]}`. It answers the new unit's id.

The views find the recording by the sorting's run record, then the project file, then its name
(`rec.kilosort4.sorting.zarr` is of `rec.bin`), in the project's folder. The unit table needs no
recording.

## What it cannot do

- **Leave the folder.** A path outside it, a link out of it or a hidden file is refused.
- **Change a recording.** The edits go to `dspk-curation.json` inside the `.sorting.zarr`, as the app's
  do; the sorter's own files stay as they are.
- **Hide what it did.** Each edit keeps who made it, through what (`mcp`) and when.
- **Install a sorter, or run a script it wrote.** It runs the sorters installed here
  ([`dspk sorters install`](/dsp-kitchen/reference/cli/sorters/)) and the scripts the app offers.

Nothing is written until `doc_save`, and edits that were not saved are lost when the agent's session
ends. The app and `dspk mcp` are two programs: each has its own copy of an open curation, and
the second to save is refused, not written over the first.

## Working in the open app

Turn on **Settings › Start › Let agents join this app**, open the recording, then start `dspk mcp`
for its project folder. It joins the app: both work on the same open curations, an agent's merge shows
in the app as it is made, **Undo** takes it back, and nobody's unsaved edits are lost when the agent
leaves. Its edits are recorded under your name in the app, through `mcp`.

The app answers on this computer only, and lets in programs that can read `.dspk/app.json`, a file only
your user can read. The file goes when the app closes; an agent still running then has to be started
again.

`dspk mcp` makes a `.dspk/` folder in the one it is given, as the app does. Its log goes to stderr
(`--verbose` for more). Every option: [`dspk mcp`](/dsp-kitchen/reference/cli/mcp/).
