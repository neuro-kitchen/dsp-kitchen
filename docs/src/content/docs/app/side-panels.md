---
title: Side panels
description: "Panels written as scripts, around any workspace: turn them on, change one, bring the built-in layout back."
sidebar:
  order: 8
---

A side panel is a small script the app draws beside its own screens. It is a preview, off by
default: turn on **Settings › Start › Side panels written as scripts**. The panels are then under
**View › Side panels**, at the left, at the right or under any workspace.

| Panel | What it shows |
|---|---|
| Units | Every unit of the open sorting: sort, filter, label, merge, undo and save |
| Quality | A summary per label, and the units that need a look |

They work in the documents the app has open: an edit made in one shows in Curate, and the units
selected in one are selected in the other.

A panel is a program that works in your open project. Take one only from somebody you trust.

## Yours

Your panels are folders in `panels/`, beside `settings.toml`. To change one of the app's, copy its
folder there from
[`packages/app/panels`](https://github.com/neuro-kitchen/dsp-kitchen/tree/main/packages/app/panels):
yours replaces the app's of the same `id`. Saving a file shows the change.

How to write one: [Panels as scripts](https://neuro-kitchen.github.io/kitchen/apps/panels/).

## Where they are

The layout is kept in `layout.json`, beside `settings.toml`. **View › Side panels › Keep the layout
with the project** writes it to the project's `.dspk/layout.json` instead, and whoever opens the
project gets it.

Ctrl+Alt+0 brings the built-in layout back and turns the scripts off; **View › Side panels › Script
panels** turns them on again. If a panel makes the app hard
to use, start it with `--safe`, or with `KITCHEN_SAFE=1`.

A browser page has no side panels.
