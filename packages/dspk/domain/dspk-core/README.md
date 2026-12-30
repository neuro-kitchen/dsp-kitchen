# dspk-core

dspk's core (`packages/dspk/domain/`): the work on one folder, with no window. It is reached through
kitchen's runtime API (`kitchen-client`), so the desktop app, `dspk mcp`, a server and a script hold
the same documents and make the same calls.

```rust
let synapse = Arc::new(Synapse::default());
let core = Core::new(&folder, vec![synapse.clone()])?;
// Calls, by whoever asks
let sorting = core.local().open_doc(&Caller::new("ana", "app"), "curation", "rec.sorting.zarr")?;
// In the same program, what is open, with no JSON
let units = synapse.curations().get(&path);
```

- `Core`: kitchen's `Local` over the folder, its `Documents` and the folder's `Recordings`.
- `Plug`: what a domain adds: kinds of document, calls, file formats, files of its own. The core
  names none; the program registers them (synapse's is `dspk_electrophysiology::plug::Synapse`).
- `Asked`: who makes a call and what they may name. A client's paths stay in the folder.
- `Recordings`: the recordings open now, stored or processed, one object each however many ask.

- `session`: the work on a project as a document: recordings, views, their steps, epochs. Edits are
  checked: an operation that is not there or a value out of range is refused with what is allowed.
- `Offers`: the scripts and recipes that are operations here, beside the built-in ones.

It answers `sources`, `source.describe` and `source.range` for the recordings the formats read, `ops`
for the operations, and runs them (`run`) on a recording. Its own calls start a run too:
`session.write` writes views of a session to `results/`, `recording.convert` copies a recording to NWB
Zarr. One run at a time; a recording is only read.

A step keeps the version of its operation. `session.updates` says which steps have a newer one,
`session.compare_version` what it would change on a part of the recording, and the session's edit
`take_version` takes it. The released description of the calls is `api.lock.json`, held by a test
(`api_lock`): names stay, schemas only grow.

Shipped with the app, not on crates.io. MIT OR Apache-2.0.
