# dspk-electrophysiology

synapse's domain part (`packages/synapse/domain/`): what the apps share about electrophysiology, as
data and with no UI. The Curation views' charts and the unit table, computed from a sorting, and the
curation service a server (`dspk serve`) computes for a page it serves; and running the sorter
programs (`sorting`): a run as plain data, launched, followed and recorded. The desktop app's synapse
plugin draws them; the operations on a sorting are [dspk-synapse](../../lib/dspk-synapse)'s.

`plug::Synapse` registers it to [dspk-core](../../../dspk/domain/dspk-core): the document `curation`, the
calls `curation.*` and `sorting.*` (the sorters, a sort started as a run, the sortings and what each was
made from, two compared), the neural formats, and which recording a sorting was made from. `dspk mcp`
gives it to its core.

Shipped with the app, not on crates.io. MIT OR Apache-2.0.
