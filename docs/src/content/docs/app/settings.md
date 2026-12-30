---
title: Settings and servers
description: "Servers, the runtime, the results folder and the theme."
sidebar:
  order: 3
---

**File → Settings…** (Ctrl+,). Every value shows its default.

| Section | What it sets |
|---|---|
| Display | Theme (light, dark or the system's) and dark plots in the light theme |
| Compute | Which runtime the app uses, and memory (below) |
| Start | Open the last recording when the app starts; let [agents](/dsp-kitchen/app/agents/#working-in-the-open-app) join the app (off by default); show [side panels written as scripts](/dsp-kitchen/app/side-panels/) (a preview, off by default) |
| Servers | Add, edit, remove and test the servers the app works with |
| Results | Where results fetched from a server go |
| About | The version, and links |

Memory is the RAM the app keeps to be fast, for every open recording: decoded chunks, processed overviews, spike windows. Automatic is a quarter of the RAM (half of what a browser reports, at most 4 GiB). Past it, the least recently used goes and is read or computed again. Also `[compute] memory` in `settings.toml`, as `"8GiB"`.

What is installed beside the app (the sorter programs, the language servers, the Python environment
scripts use) is in **Programs**, not Settings.

![Settings with the compute runtime menu open: automatic, wgpu, CUDA or CPU](/dsp-kitchen/img/app/10_Settings-select-runtime.png)

## Add a server

You need a [running server](/dsp-kitchen/deploy/run/) and an
[identity file](/dsp-kitchen/deploy/clients/) for this client.

1. In Settings, **Add server**: a name, its address (`192.168.1.20:50051`), the name on its certificate
   and your identity file.
2. **Test** connects and reports what it finds.

## Open from a server

**File → Open from server…** picks a server and walks its data root. Open a recording to view it in
Explore (read on the server), or fetch a file or folder, such as a sorting, into the results folder.

A remote recording behaves like a local one. A sort started on it runs on the server, and its
progress shows like the app's other jobs.

## People

The person button at the right of the title bar says who works: a name, or **Guest**. Pick
someone from its menu, or **People…** to add one (a name, and optionally a lab and an
[ORCID iD](https://orcid.org)) or forget one. Names are kept in `people.json` in the app's folder;
there are no passwords.

The name is written on what you save: a curation's edits, and a recording's
[session metadata](/dsp-kitchen/app/explore/#session-and-subject) can list you as an
experimenter. A guest's edits say `guest`, with no name. The app records nothing about what you do:
**Analysis → This session** lists what this session made (sorts, pipeline runs, files saved),
and it is gone when the app closes.

## The settings file

The Settings screen writes `settings.toml` in the app's folder (`~/.config/dspk-app/` on Linux,
`%APPDATA%\dspk-app\` on Windows). You can edit it by hand: the app applies the change while it
runs, except the compute runtime, which takes effect at the next start. Comments you add are kept.

```toml
[appearance]
theme = "system"        # "system" | "dark" | "light"
accent = "app"          # "app" or a colour as "#rrggbb"
dark_plots = false      # keep plots dark in the light theme

[start]
reopen_last = false     # open the last recording when the app starts

[agents]
join = false            # let `dspk mcp`, started for the open project, work in the running app

[panels]
scripts = false         # side panels written as scripts (a preview): the app's, and yours in panels/ beside this file

[compute]
runtime = "automatic"   # "automatic" | "wgpu" | "cuda" | "cpu"

[remote]
results_dir = ""        # where results fetched from servers go; "" is ~/dspk/remote
```

Delete a line to go back to its default. A line the app does not understand keeps its default and
is named in the status line. Keys are in [`keybindings.toml`](/dsp-kitchen/app/keyboard/#change-the-keys),
beside it.
