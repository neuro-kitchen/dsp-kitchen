---
title: Versions and promises
description: "What stays the same when dspk changes: the numbers of a project, its files, and the core API."
sidebar:
  order: 2
---

A project made today gives the same numbers after an update. When an operation gets better, the
project says so and you choose, on your own recording, whether to take it.

## The version of a step

Every operation has a version that stands for its numbers. A step keeps the version it was made with,
in the session, in a recipe and in the spec written beside an output (`"version": 1` among its fields).

- A step that says no version has version 1. While an operation has one version, its steps say none:
  today every operation has one.
- A new step takes the newest version. Opening, copying or running a project never changes one.
- An operation gets a new version when its results change by more than its reference tests allow. A
  faster way to the same numbers is not a new version.
- An older version stays in dspk and computes what it did. Keeping it is a right choice.
- The version is part of what identifies a result (the processed views, the fits and the runs dspk
  reuses), so results of two versions are never mixed.

## Taking a newer version

In the app, a step with one says **newer version**. It opens a comparison on a short part of your
recording: both traces over each other, the difference on its own scale, and how large it is. **Take**
changes the step, and undo gives the older one back; **Keep** changes nothing.

An agent or a script does the same through the core:

| Call | What it does |
|---|---|
| `session.updates` | The steps with a newer version: the one they have, the newest, and what changed |
| `session.compare_version` | Both versions on a part of the recording: the largest difference and where it is, its rms, relative to the signal, and both envelopes. A run, so it can be cancelled |
| `take_version` | An edit of the session: the step has the newest version, or the one named |

Resampling and level crossings are not drawn on a view, so they cannot be compared this way: write the
view with each version and compare the files.

## What we promise from 0.1.0

Until 0.1.0 anything may still change, though the rules below are already followed and tested.

**The numbers of a project.** A project gives the same numbers in every later version, within the
tolerance of the reference tests, on the same kind of device. The values those tests compare with are
kept in the repository and are not rewritten.

**Your files.** Sessions, recipes, curations, events, epochs, run records, layouts and panels say the
version of their form. dspk reads every form since 0.0.17: an older one is brought up to date in memory,
and written only when you save. A file of a newer dspk than yours is refused, or opened to read only,
with a sentence that says so. It is never written over.

**The core API.** What programs, scripts and agents call keeps its names. A call may take a new field
that can be left out, and its answer may say more. No field is removed or changes its meaning. A test
holds the released description of every call and document.

## What we do not promise

- **Equal bits.** Another GPU, driver or compute backend rounds differently. The tolerance is the
  reference tests', for each operation.
- **Your scripts.** A script is recorded by its content, and the project does not keep an older copy.
  Keep scripts in version control.
- **Sorters.** A sorting records the program that made it, its version and its settings. Sorting again
  with another version of a sorter can find other units; the sorting you have does not change.
- **Metrics of curated units.** They are computed again from the sorting, and may get better. The labels,
  merges and splits you made stay.
- **Speed**, the look of the app, and what the Rust crates export: a crate follows semantic versioning on
  its own.
- **The caches** in `.dspk/`. They can be deleted at any time and are made again.
