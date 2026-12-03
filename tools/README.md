# Plugins

Separate programs the front ends run; they are never linked into them, so each keeps its own
licence and release.

- `sorter-kilosort/`, `sorter-ms5/`, `sorter-si/`: the sorter programs `dspk-sort-kilosort`
  (Kilosort4, EMUsort; GPL-3.0), `dspk-sort-ms5` (MountainSort 5; Apache-2.0) and `dspk-sort-si`
  (SpyKING CIRCUS 2, Tridesclous 2; MIT OR Apache-2.0), each `dspk-sorter-cli`'s `main` over its
  sorters. `dspk sort` and the app's Sorting run them; `dspk sorters install` installs them.
- `app/`: plugins of the desktop app (`dspk-app`); none yet.
