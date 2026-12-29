# Script panels (trial)

A dspk panel written as one JavaScript file ([`panels/units/main.js`](panels/units/main.js)), drawn
natively by GPUI through `gpui-shell`. The script reaches dspk by one module with a few calls
([`src/socket.rs`](src/socket.rs)); it has no files, network or programs.

```bash
cd playground/12_script_panels
cargo run --profile validate -- <x.sorting.zarr>     # --read-only: it may look, not save
```

Save `main.js` while the window is open and it changes; a broken file keeps the last panel that worked.

A trial with its own lock file, not part of the app. Seen on 2026-12-29: sort, filter, label, merge, undo
and save work; edits kept by the program survive a change of the script; `gpui-shell` 1.2.0 does not
compile for the browser (`errno`).
