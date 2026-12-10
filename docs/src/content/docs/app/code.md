---
title: Code
description: "Scripts in the app: write, run, and add them to the pipeline."
sidebar:
  order: 6
---

The Code workspace (Ctrl/⌘+Alt+C, at the right of the title bar) is kitchen's, shared by every
kitchen app. In dsp-kitchen a script gets the open recording as its context, and its ports are
`signal`, `events`, `table` or `sorting`.

| Part | What it does |
|---|---|
| Scripts | Your files, in `dspk-app/scripts/` of the app's folder (`~/.config/` on Linux); **+** makes a new one |
| Editor | Tabs; **Save** shows in a tab while it has unsaved edits. ty and ruff (Python) and rust-analyzer (Rust) give completion and diagnostics: **Programs → Language servers** finds or installs them |
| Output | What a run printed |
| Console | A Python prompt with the session's tables (units, channels) |
| Add to pipeline | A script marked `@dspk.op` goes on the [Pipeline](/dsp-kitchen/app/pipeline/) canvas, its parameters at their defaults |

## Which Python runs a script

The first that applies:

1. The environment attached to the project (**Programs → Language servers**, Python: **This project**);
2. the project's `.venv`;
3. `$VIRTUAL_ENV`;
4. the one set for every project (same page: **Every project**).

## In a browser

The page keeps scripts in the browser's storage. They run on the server the page came from
(`dspk serve --web`, paired with control); a page on its own writes and keeps them but runs none.

To write a `@dspk.op` step, see [Custom operations](/dsp-kitchen/learn/python/custom-operations/);
a band-pass from scipy, and the same in Rust, step by step: [Your own filter](/dsp-kitchen/learn/get-started/your-own-filter/).
A script can also hand the recording to another tool with dspk reading it, such as Kilosort 4
([dspk as a data loader](/dsp-kitchen/learn/python/recordings/#dspk-as-another-tools-data-loader)).
