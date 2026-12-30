# Changelog

All notable changes, newest first. Versions follow [Semantic Versioning](https://semver.org); in
0.0.x any release may change the API. The crates, the Python package and `dspk-sorters` share one
version number.

## Unreleased

### Added

- **Closing the app asks about curation not saved yet** (close button, the system's request, Ctrl+Q):
  Cancel, Close without saving, or Save and close; a save that fails keeps the app open.
- **Reference numbers for every pipeline op** (`dspk-pipeline`, `tests/references`), and one view
  compared bit for bit between the desktop, QUIC and a page (`dspk-stream`, `view_three_ways`).
  GitHub runs both, with curation, metrics and the headless app, on every pull request that touches Rust.
- Each pipeline op has a version (`Node::version`), raised when its numbers change.
- **A sorting's curation is a document of kitchen's core API** (`dspk_electrophysiology::curation`,
  `Curations`): edits are checked, applied together or not at all, undone whoever made them, and
  saved only over the file that was read. Six described calls (`curation.units`, `curation.unit`,
  `curation.views`, `curation.channel`, `curation.split`, `curation.files`) read it. The app and
  the page work on it.
- **One core** (`dspk-core`): a project's session, recordings, processing, sorting and views behind one
  API, with no window. The app works on it, and others can join the same project.
- **`dspk mcp`**: an agent works through that API, by itself or joined to the open app (Settings ›
  Start: "Let agents join this app"; off by default). What it changes shows at once and can be undone.
- **Side panels written as scripts**, reloaded when saved (`dspk-app --safe` starts without them).
  Units and Quality come with the app as examples to copy. Desktop only.
- **A step keeps the version it was made with.** When an operation gets a newer one the step says so,
  and both can be compared on your recording before you take it. Files written by a newer dspk are
  refused or opened read-only, never overwritten.
- **A page comes back after a lost connection**, to the same documents and with its unsaved edits.
- `dspk serve --share-folder`: people who are paired may open the whole project folder; off by default.
- `dspk serve --view-cache-gib` (10 by default): the processed views a server keeps on disk stay
  within this size; the ones used longest ago go first, never one that is open.

### Fixed

- **After a merge, split or unmerge a unit kept the old unit's numbers.** Rate, ISI violations,
  presence and amplitude cutoff are computed again from its spikes; SNR and score, which need the
  recording's noise, show "–".
- Overviews and tiles kept on disk are matched by the ops' versions too, so a changed filter never
  shows old numbers.
- A run says "unsaved" when edits already saved were undone.
- **Ctrl+Z in Curation undid the project's last change**, not the curation's: it could close the sorting.
- Curation's plots were empty until the first click, and the keyboard did nothing after a view closed.
- **A page that came back used the WebSocket, never QUIC**: only the visit that paired asked at the right
  address, later ones were told "not found" and fell back without a word.
- The File menu had Quit twice.
- A snapshot image could have blank columns while the overview was still being built.
- **An output written again in its place showed the old signal**, from the copy kept open or from an
  overview made while it was being written.
- An edited script, or channel map file, is another step: its results are not taken for the old one's.
- `dspk serve` stops building a recording's overview when nobody has the recording open.
- The app asks before sorting the same part again also when the sorter reads the processed copy.

### Changed

- Undo takes back the last edit whoever made it, an agent's too.
- A session or curation file changed by another program asks what to keep instead of loading over yours.
- Writing a copy and sorting take the graphics card for themselves; views are computed on the CPU
  meanwhile. A write is refused while a live chain runs on the same recording.
- Writing never replaces a `.zarr` that dspk did not make.
- The app, `dspk serve` and `dspk sort` start sorters through one module without a window
  (`dspk_electrophysiology::sorting`), from a plain `SortRequest`.

## 0.0.17 — 2026-12-28

### Added

- **dspk-live, the live app** (`apps/live/app`): made of the same core as dspk-app with the
  devices on and no spike sorting. It opens on the devices; a tap opened in Explore follows the
  run with its **live bar** in the timeline: the device's state (Idle, Preview, Recording,
  Faulted), Preview / Record / Stop / Mark for the director, Live / Return to live. Its
  preferences, layout and recent files are its own (`<config>/dspk-live/`).
- **Live video in Devices**: a device's video taps are listed under Video; one click decodes it
  as it arrives (kitchen-views' live H.264) and shows it under the strip, with its size, rate,
  drops and decode latency. After a lost frame nothing is shown until the next keyframe (no
  smeared pictures); the old live GUI dropped single frames and smeared until then.
- `dspk device network`: the machine's interfaces and link speeds, RDMA devices, and which
  low-latency socket options the kernel grants (replaces `bench-fabric`).
- **A device keeps its own session database** (`<data>/session.db`, turso), in Preview as in
  Recording: every session line, every pipeline revision with its spec and the sample it applies
  from (a threshold changed while recording is found with its sample), marks, and each client's
  clock comparison. It needs no coordinator.
- **Clock rate:** clients fit offset and rate over their clock exchanges (kitchen-stream) and send
  both; the device keeps them (`clock_sync.rate_ppm`), so recordings of several devices line up
  over a night. `DeviceClient::clock_fit()`.
- **Closed loop on the device:** a chain's crossings fire an actuator (`"live": {"actuate":
  {"actuator": "log"}}`); each firing is logged with its latency from the sample. `log` is on every
  device; hardware ports plug in as actuators.
- **Taps in shared memory** for programs on the same machine (`[local] shm = true`):
  `/dev/shm/dspk-<device>-<tap>`, the network's bytes; `dspk device read-shm`.
- `benchmarks/signal-operations/raw_codecs.py` and `raw_codecs_nwb.py`: Zarr codecs and chunk
  shapes for raw int16 recordings (size, write, window reads) and whether pynwb reads them.

### Changed

- **The app core moved to `packages/app/ui`** (dspk-app-runtime, -viewmodels, -api, -views), so
  dspk-app and dspk-live are both made of it; `apps/desktop` keeps dspk-app's entry, web and the
  synapse plugin. Widgets come from kitchen-ui through one place (`api::ui::widgets`); dspk's
  copies of kitchen-ui's panes, edges and rails are gone, and its pane header and tool rail
  moved to kitchen-ui. Every screen is a folder.
- **Live streaming is kitchen-stream's** (frames by deadline or datagram, video as data, the
  clock, socket options); dspk-stream keeps the device protocol on it. `apps/live` holds
  `app/` (dspk-live), `device/` (dspk-device, dspk-coordinator) and `legacy/` (the first live
  GUI, until dspk-live shows live video).

- **GPUI 0.3.0 from its own repository** ([zed-industries/gpui](https://github.com/zed-industries/gpui)),
  through gpui-kit 1.2.0, instead of the gpui-pre snapshots; every other dependency at its latest
  stable version. GPUI draws with wgpu 31, CubeCL computes with wgpu 30: both are in the build.
- **The browser app opens on one progress bar** (kitchen's start page): the list of checks, the megabytes
  and Skip are gone; a message shows only when the app cannot run.
- A view shows the overview, not tiles, for windows of more than 64 samples per column, and no
  tiles are computed for them. The background overview waits while the tiles play.
- One tile file has one writer: a second store of the same chain keeps its tiles in memory.
- `ProcessedSignal::frozen` is now `overview_complete`.
- The SpikeInterface-based sorters share their preprocessing, features, matching windows and final
  merges; the longest functions and files are split. Results are meant to be the same.

### Removed

- **Explore's Sorting panel and Epochs panel**, which nothing opened any more, and the unused
  one-undo-per-drag gesture. Attached sortings, epochs and undo work as before.
- Formats of our own from before 0.0.11: the `curation.json` edit log, `.npy` nodes in place of Zarr
  arrays, old default view names, old app preferences. An early `.sorting.zarr` with templates
  stored per unit id is refused with a clear error: sort the recording again.
- Public items nothing used:
  - dspk: `io::live::codec_bench`, `LiveLayout::bytes_per_second`, `RingStats::use_fraction`,
    `RawBinWriter::bytes_written`, the typed `read_npy_*` / `write_npy_*`, `read_optional_array`,
    `read_optional_array_in`, `min_max_decimate`, `Pyramid::column_samples`.
  - dspk-ops: `base::mask`, three `SampleRate` duration methods, `RationalTime::to_sample_index`,
    `SignalChunk::as_mut_slice`, `ChunkSchedule::into_windows`, `RecordingSource::read_channel`,
    `SlicedRecording::sample_offset`, `FilterSpec::with_order`.
  - dspk-pipeline: `ProcessedChains::remove_drv`, `ProcessedSignal::{with_input_cache, budget}`,
    `Preview::budget`, `TileStore::reset`, `AHEAD_SECS`.
  - dspk-stream: `list_over`, `Session::with_max_message_bytes`, `Jobs::audit_path`,
    `DeviceClient::clock_estimate`.
  - dspk-synapse: `SortingOutput::{from_clustered_spikes, from_motor_units}`,
    `extract_snippets_single_channel`, `SnippetOptions::at_rate`, `compute_sort_composite_score`,
    `SnippetBatch::{as_flat_slice, as_flat_slice_mut}`, `UnitQualityLabel::{Good, Mua}`,
    `curation::LEGACY_CURATION_FILE`.

### Fixed

- **Work that never ended in the viewer:** a paused window of more tiles than the store keeps was
  computed over and over; an overview whose filter settles over a long time was retried for ever,
  holding back every other one; it also asked for far more free GPU memory than it uses. A
  background worker that keeps failing now stops, with a warning.
- Dragging a parameter asks for one GPU memory clean-up, not one per value; views are told of new
  overview pages at most every 100 ms.
- **A sensor that restarts its packet count** no longer counts as billions of lost packets (written
  as zeros); repeated and late packets are dropped.
- **`raw.bin` to Zarr keeps the block log:** the clocks and the samples lost.
- A device run that ends by itself no longer blocks the device.
- A recipe value of the wrong type is refused, instead of being accepted and ignored.
- Curation: a sorting written again at the same path is read again; an unmerge that does not apply
  no longer uses up the merge; phy folders keep `composite_score`.
- **Two live subscriptions on one connection no longer lose each other's frames** (each read
  every datagram and stream of the connection); frames over 65 535 datagrams are refused, not
  cut; the sequence is no longer cut to 32 bits.
- The rig's coordinator container: the device image now ships `dspk-coordinator` too.
- The browser build: the Inspector's video settings are left out of it, as the video panel is.
- The generator's float64 samples are µV, as its other float formats.

## 0.0.16 — 2026-12-10

### Changed

- **Sorting and Curation are one workspace, Spike sorting,** with a Sort / Curate toggle and a run
  picker: each run carries a badge (curated, unsaved edits, untouched). Curate is greyed out until
  a run exists; a sorting still opens on its own, without its recording. A recording opens in the
  mode it was left in, or in Curate when a sorting is linked. Runs on disk beside the recording
  are listed too. Sessions saved with the Curation workspace open in Spike sorting; Ctrl+1–3 are
  Explore, Spike sorting, Analysis.
- **The menu row names the workspace** (its icon and name, left) and holds Spike sorting's
  controls: the run picker and Open sorting after the menus, Sort | Curate in the right corner
  (icons when the window is narrow).
- **Curate shows its keys** as chips beside Merge (G), Split (S, new) and Save (Ctrl+S); the
  labels are one Label menu, each with its key.
- **Sort's parameters have controls of their kind** (dropdown, switch, number, list, "auto"),
  grouped and marked when changed, with reset. On the left, a Settings card sums up what Run
  will do, and a Run card shows the bar, stage and elapsed time.
- **Sorters read the raw recording.** Every dspk sorter preprocesses on its own; a sorter
  declares `input` (`raw` or `processed`) in its description, and Sort says which one it reads.
- **Table columns fit their contents** (sampled, up to 360 px) and can still be dragged; compact
  lists fill their width. Right-click a row for the table's menu (Show thumbnails).
- Quit (Ctrl+Q) is the shell's; the app's own Quit command, bound to the same key, is gone.
- **A recording's folder is its project.** Opening a recording opens its session
  (`.dspk/session.json`, made the first time), so each folder keeps its own views, pipelines and
  sortings. A folder the app cannot write keeps it in the cache folder. Undo starts again when the
  session changes. `project.dspk.json` beside the recording lists it and everything made from it
  (sortings, Write outputs, the derived store, a converted copy), each with what it came from, by
  which version and when, in paths relative to the folder. Write outputs go to `results/` (not the
  cache); a result of a result stays in the same project. Opening `project.dspk.json` opens its
  recording, and Curation lists the sortings it names, wherever they are kept.
- **Epochs in a recording dspk converted are saved in the file,** as NWB's `/intervals/epochs`
  (label, kind, notes), so other NWB tools see them; anywhere else they stay in `<rec>.dspk.zarr`
  (a recording you brought is never written). The older `.epochs.zarr` is no longer read.
- **Sort's part of the recording** is one control, shared across the app: Whole, Visible or an
  epoch from a list fill Start and Duration; typing makes it custom.
- **Sort's right panel has Parameters | Runs.** Parameters are listed by stage (Preprocessing,
  Detection, Clustering…), and a switch holds the values it turns on (`do_bandpass` →
  `bandpass_*`, folded while off), with a search, Changed only and Reset. The sorter programs say
  each parameter's stage and what it enables in `describe`. Runs are listed newest first under
  Today and Earlier, each as sorter · part · when ("Today 14:17").
- **Compare runs is A vs B:** both runs are picked by sorter, part and date, each with its own
  summary, and the table's columns are labelled.
- The sorter's notes on the left (what it reads, steps not applied, licence, programs) are chips
  with their explanation on hover.
- **Docs and README checked against 0.0.16.** A README for newcomers (what it does, how to get
  each app, quick starts from the tests); the crate table moves to Reference › Organization,
  which marks what is published. New: the Code page; the project folder (`.dspk/session.json`,
  `results/`) on Sessions; Settings' sections as they are; `dspk::core` / `dspk::io` paths in
  place of the former `dspk-core` / `dspk-io` crates; install commands for the app and the CLI
  (`cargo install --git … --tag v0.0.16`).
- **On kitchen 0.0.17** (its release tag; kitchen-math 0.0.4, kitchen-compute 0.0.3 and
  neuro-io 0.0.6 from crates.io). The worker-to-UI channel and the lock that never waits on a browser page's main
  thread now come from kitchen-threads (they started here); lucem and garnish use the same ones.

### Added

- **Convert a recording to NWB Zarr, when you say so.** A SpikeGLX or raw `.bin` opens as it is,
  and Explore offers an NWB Zarr copy (`rec.ap.bin` → `rec.ap.nwb.zarr`): Convert… (beside the
  recording, or a folder you choose), Not now, or Keep as it is (remembered in the project). neuro-io reads it and writes NWB with the stored
  values and their gain; the original is never written. The copy is listed in the project and
  opens; opening the original afterwards offers Open the copy.
- **dspk as another tool's data loader:** `dspk.io.as_array(rec)` is a recording as an array of
  `(samples, channels)` that reads only the samples sliced, for every format dspk opens. Kilosort 4
  sorts through it (`run_kilosort(..., file_object=dspk.io.as_array(rec))`); course page
  *Kilosort 4 reading through dspk*.
- **Your own filter** (Learn › Get started): a scipy band-pass and the same in Rust as `script`
  nodes, from Python, a spec and the app, measured against dspk's own `iir` and scipy
  (`benchmarks/signal-operations/script_nodes.py`). A script's `sample_rate` parameter is the
  recording's unless the node sets it, in the app and in `.apply` / `.write`.

- **Programs window** (Help → Programs…, title bar): the sorter programs this version runs, what
  each sorts with, installed or not, size and path, Show in folder, Remove, Install.
- **Each run keeps its parameters** in `dspk-run.json` inside its sorting: its id (the date-time
  it started), sorter, programs, recording and part, probe, input, device, every parameter with
  its default and whether it changed. Code lists them under `runs/`; Reuse on a run takes its
  sorter and changed parameters for the next run.
- **Pipeline sources have a part of the recording** (Inspector → Source): Whole, Visible, an epoch
  or typed times; Write outputs reads only that part.
- Help has Documentation and Report an issue; Settings lists its pages in groups.

### Fixed

- **The Pipeline keeps to the open recording.** Deleting its last output brought every other
  recording's chains onto the canvas; an output added on the canvas was a Write, so Explore had no
  view and Processing nothing to show. A new output on the canvas is now a View, and an edit
  the session does not take whole is drawn again from the session, so no leftover chain comes
  back later.
- **An operation added from the menu stayed off the canvas** when another recording's chain
  already had a node of that name (`teager_kaiser`): the new node joined that chain. What is
  added on the canvas now gets a name of its own across the session.
- **Without a recording open, every workspace says to open one first** (with the recent
  recordings), and the Pipeline no longer shows the last session's chains at start. The Code
  dock still works.
- **One Open…** instead of Open file… and Open project…. On the desktop the file chooser opens
  a `.bin`, a `.wav`, a project file, or any file inside a `.zarr` (that recording). In a page on
  its own, Open… picks a folder: a project's folder opens its recording, several recordings with
  no project ask "Which recording?" in a short list, never the server's file browser.
- Converting to NWB Zarr compresses with zstd (neuro-io 0.0.7) instead of gzip: reading a
  gzip copy was several times slower than the raw `.bin`.
- **Curate's key chips** (Merge G, Split S, Save Ctrl+S) show while Ctrl is held, as everywhere
  else.

- Explore: choosing how many channels to show no longer stops scrolling through the rest.
- Similar units: a click takes a unit out of the selection as well as adding it; All and None.
- Progress bars: a sorter's log lines no longer move the bar backwards.
- Pipeline shows only the open recording's chains: other recordings' chains no longer appear
  greyed out on the canvas (they stay in the session, unchanged).

## 0.0.15 — 2026-12-03

### Added

- **Phy folders in the browser.** The viewer (GitHub Pages) opens a Phy / Kilosort folder for
  curation, read in the page (neuro-io 0.0.4): its arrays and tables, without the recording and
  the per-spike features. 0.0.14's notes announced this, but it took `.sorting.zarr` folders only.

### Changed

- **TLS on aws-lc-rs**, with post-quantum key exchange (X25519MLKEM768) first: the stream's QUIC,
  WebTransport and TCP, and the hub's downloads. Was ring.

## 0.0.14 — 2026-12-03

The repository is cut by what each crate is for (plan 52), on kitchen's shared core: packages
(libraries), apps (how people use them), tools (programs the apps run). Fewer crates on crates.io;
every vendor file read by neuro-io; one table (kitchen-table) on every target.

### Changed

- **Layout.** `packages/hub/`, `packages/dspk/`, `packages/synapse/` (`lib/`, `sorters/`,
  `domain/`) and `packages/python/` (the bindings in `bindings/`, the Python code, tests, wheels),
  `apps/` (`desktop/`, `live/`, `cli/`), `tools/` (the sorter programs), `benchmarks/`.
  `cargo xtask check-layers` reads each crate's place from its folder: packages see packages
  (synapse sees dspk, never the other way), apps see packages, a plugin sees its app's `api/` only,
  tools see packages only (`kitchen.toml`).
- **The dspk crates.** `dspk-ops` holds the base types (the former `dspk-core`, now
  `dspk_ops::base`; `dspk::core` still names it) and the CubeCL operations; `dspk` the stable parts
  as features (`io`, `zarr`, `view`, `view-gpu`, `live-source`);
  `dspk-pipeline` and `dspk-stream` (with the device library behind `live`,
  `dspk_stream::device`) stay crates of their own, so an edit there rebuilds as much as before
  (measured: 75 s against 76 s; 110 s with everything in `dspk`). `dspk-core`, `dspk-io`,
  `dspk-view`, `dspk-device` and `dspk-table` are not released any more.
- **`dspk-hub`** is its own package (`packages/hub`), knowing no domain: the catalog
  (`Catalog::load_with`), the cache, verified downloads, and released programs (`programs`:
  install, locate, a manifest per program). dspk's `hub` features are gone; synapse's catalog and
  pulls are `dspk_synapse::catalog` (feature `hub`).
- **The sorter programs.** `dspk-cli-sorter` is replaced by one program per sorter family, each
  under its upstream's licence: `dspk-sort-kilosort` (Kilosort4, EMUsort; GPL-3.0-only),
  `dspk-sort-ms5` (MountainSort 5; Apache-2.0), `dspk-sort-si` (SpyKING CIRCUS 2, Tridesclous 2;
  MIT OR Apache-2.0), each with its own release manifest. `dspk sort`, `dspk sorters install`,
  `serve` and the app run the program of the sorter asked for. Environment:
  `DSPK_SORT_KILOSORT_BIN`, `DSPK_SORT_MS5_BIN`, `DSPK_SORT_SI_BIN` (was `DSPK_CLI_SORTER_BIN`),
  `DSPK_SORTERS_RELEASE_URL`. Their shared `main` is `dspk-sorter-cli`.
- **The sorter contract.** Every sorter implements `dspk_synapse::sorter::Sorter` (`info`: name,
  licence, its parameters' JSON Schema and defaults; `run` with JSON parameters). A program's flags
  are made from the schema: nested groups are joined (`--drift-nblocks`), `none` empties an option,
  lists are comma-separated, so **Kilosort4's and EMUsort's nested flags change name**.
  `describe` (interface 1) adds `title`, `license`, `schema` and `defaults`.
- **dspk-synapse has one module per stage:** `types` (was `core`), `detection`, `extraction`,
  `features`, `spatial`, `clustering` (was `sorting`), `matching`, `templates`, `metrics`,
  `curation`, `io` (`nwb`, `spikeglx`, `mtscomp`, `sorting`), `probe`, `emg` (cBSS, conduction
  velocity), `sorter` (the contract). SpyKING CIRCUS 2's components (`sorter::components`) joined
  their stages; whole-recording detection is `detection::recording` (was `streaming`), sortings
  on disk are `io::sorting` (was `storage`). Removed paths: `storage`, `streaming`, `io::probe`,
  `io::synthetic` (`dspk_ops::base::recording::synthetic`), `sorter::windows`
  (`dspk_ops::stages::windows`), and the `io` re-exports of neuro-io's files (use `neuro_io`).
  `PeakSign` is `SpikePolarity`, `Peak` is `SpikeEvent`. The Curation views and the unit table are
  `dspk-electrophysiology` (`packages/synapse/domain`).
- **Generic methods are dspk-ops'** (synapse keeps what needs a probe, a unit or a sorting):
  detection (`events::detect`), snippets and averages (`events::snippets`, `events::average`, one
  Welford kernel), FFT and wavelets (`transform::{fft, wavelet}`), matching pursuit, circus-omp,
  local SVD, L1 similarity, truncated SVD (`linalg`), kriging (`spatial`), locally exclusive peaks
  (`peaks::exclusive`), the binomial tail (`math::binomial`), Llobet contamination (`metrics`), the
  window runner and device windows (`stages::{walk, windows}`). Device pipelines are
  `dspk_ops::stages` (`StageChain`, `Stage`, `ChainWorkspace`; Python keeps `dspk.ops.Pipeline`).
  dspk-ops carries SpikeInterface's MIT notice for its ports.
- **The desktop app** is cut into `dspk-app-runtime` (platform, servers and jobs, work pool, the
  sources plugins register) → `dspk-app-viewmodels` (the store, one view-model per screen, the
  `AppPlugin` contract; no drawing) → `dspk-app-api` (what a plugin may use) →
  `dspk-app-views` (the screens and commands). `dspk-app-core` is gone; the synapse plugin depends
  on the API only. A plugin's openers and synthetic recordings are its `Sources`.
- **The `dspk-device` program** is built from `apps/live` (`cargo build -p dspk-live --bin
  dspk-device`); its library is `dspk-stream`'s `live` feature.
- **Files are read by neuro-io** (0.0.2): Phy folders, `.sorting.zarr`, templates, NWB `/units`,
  `/intervals` and acquisition series, mtscomp `.cbin`, probe types; `dspk::io::neuro` serves any
  neuro-io recording as a dspk source (µV, exact rates). SpikeGLX gains and site positions are
  neuro-io's too.
- **Tables are kitchen-table's** (Arrow): the curation unit table is the same on the desktop and
  in a browser (the `table` features are gone), pipeline event tables are written as Parquet
  through it. Polars is no longer built.
- **Clustering and event trains are dspk-ops'** (`dspk_ops::cluster`: k-means, e-means, GMM,
  HDBSCAN, density peaks, bipartite, KDE merging, subsampling; `dspk_ops::events`: correlograms,
  rates and bursts, STA and PSTH); dspk-synapse re-exports them where they were.
- **Only libraries are published:** the apps, the tools, the Python bindings and `dspk-session`
  ship as binaries, wheels and releases (`publish = false`).
- **Pipeline** sits in the shared corner of the title bar and left Explore; Analytics is named
  Analysis (sessions that say Analytics still load).
- On kitchen 0.0.14 (gpui-kit 0.11, kitchen-table) and kitchen-compute 0.0.2: the backend choice
  (`DSPK_BACKEND`; `DSPK_RUNTIME` still read), the device-memory budget and the lost-GPU fallback
  are kitchen-compute's; downloads and their cache are kitchen-downloads'.
- `rustfmt.toml` (120 wide); the workspace is formatted and CI checks it.

### Performance

- k-means assigns points by `‖x‖² + ‖c‖² − 2 x·c` with one matmul where that was faster on both
  cuda and wgpu (`d ≥ 48`, or `d ≥ 32` with `k ≥ 128`): 3–13× at 64 features
  (`benchmarks/kernels` `bench_cluster`). e-means does the same at `d ≥ 32` with `k ≥ 128` (up to
  4×), and the GMM's E-step whitens with the precisions' Cholesky factors in one batched matmul at
  `d ≥ 32`, or `d ≥ 16` with `k ≥ 16` (up to 1.7×). Each is a variant beside the untouched
  original, chosen with `KMeansOptions::assign` / `EMeansOptions::assign` (`Assign`: `auto`,
  `original`, `norm-identity`) and `GmmClusterer::e_step` (`GmmEStep`: `auto`, `original`,
  `whitened`), also `assign=` / `e_step=` in Python; `auto` (the default) takes the variant only
  where it was faster with the same result. Row mean/std by plane shuffles was measured and not
  adopted (`RowReduce`). Measured and not adopted (slower on at least one runtime;
  kept as options with their benchmarks): the matched filter's correlation through the FIR set,
  matching pursuit and local SVD features by matmul.
- Session and settings reads, watches and writes, and the channel-map export, run off the UI
  thread; writes are debounced and flushed when the app quits.

### Behaviour changes

- **k-means, e-means and the GMM at the sizes above** sum distances in another order: labels can
  differ where two centres (components) are near-tied. `pin_tuned_choices` keeps the element-by-element
  assignment for reproducible runs.

- **Template similarity is L1 everywhere** (SpikeInterface's, support union): curation, the Phy
  export's `similar_templates` and Python's `template_similarity` (was the largest lagged cosine).
- **Neuropixels 1.0 site positions follow SpikeGLX** (x 27 / 59 / 11 / 43 µm); NP 2.0 type 2013
  has gain 100. Positions and gains are read through neuro-io.

### Fixed

- **A pairing code never reaches a log.** `dspk serve --pair` and `dspk clients pair` show it on the terminal only;
  without one, `dspk clients pair --out FILE` writes it to a file only you can read. The container does not
  make a code at start any more: `podman exec -it <container> dspk clients pair`.
- **MountainSort 5 gives the same units every time.** The result could change with the matrix routine the
  autotuner had saved (167 or 179 units on one 45 s, 384-channel recording). `reproducible` (default `true`, as
  Kilosort4's) fixes those choices, on the threads the sorter starts too. SpyKING CIRCUS 2 and Tridesclous 2
  have it as well; on that recording their units are the same and their spike counts move by less than 0.05 %.
- **EMUsort on many channels.** Its channel-delay step asked the device for 4.2 GB at once on 384 channels
  (a crash on an 8 GB GPU); it now works through groups of channel pairs, 256 MB at a time.
- App tests open their recordings in emptied folders of their own (they shared one, and a run
  could open the previous run's graph).
- `url` 2.5.9 (RUSTSEC-2026-0592); `zstd-safe` 7.4.2.

## 0.0.13 — 2026-11-21

Never fully released: only `dspk-app` reached PyPI. These changes are part of 0.0.14.

### Added

- **Drift estimation & on-device correction in Kilosort4.** `kilosort4::drift` estimates rigid
  and non-rigid (`2 · nblocks − 1` half-overlapping depth blocks) shifts from universal-template
  spike depth × logarithmic-amplitude fingerprints (`estimate_drift`, 10 rigid rounds + 3D reflect
  Gaussian smoothing and 10× upsampling) and applies Gaussian kriging interpolation
  (`DriftCorrector`) on the device after whitening.
- **Standalone Curation, Affinity rail & Explore improvements.** Curation opens `.sorting.zarr` or
  Phy folders without a loaded recording and adds the left **Affinity** rail, **Source** picker,
  and a stacked **Raster + Traces** bottom strip. Explore adds **Processing Quick Start** recipes
  for empty chains, configurable raster tick width/height, cooperative view cancellation, searchable
  shortcuts, notifications, and multi-source view support with wide processed overviews.
- **Browser viewer (`dspk-app-web`) upgrades.** Added NWB-Zarr browser reading, multi-core
  nearest-view overview building, WebTransport support (with WebSocket fallback), and a new
  animated neural spike WebAssembly loading page (`montserrat-dspk.woff2`).

### Performance

- **Kilosort4 detection & drift kernels (`wgpu` & `cuda`):** staged `ic` and `weights` tables in
  workgroup shared memory inside `centre_response_kernel` to eliminate per-thread register spilling
  in WGSL, maximized unfused `tile_y` alongside shared-memory-guarded `neighbour_max_score_kernel`,
  reused device buffers with `download_prefix`, added amplitude-only `spike_amplitudes_kernel` for
  `STAGE_DRIFT`, and precomputed per-batch kriging matrices in `DriftCorrector` (within a 256 MiB
  budget). Cuts 383-channel Neuropixels `wgpu` sorting from `250.5 s` to `23.6 s` (`22×` faster
  drift pass, `21×` faster detection pass) and CUDA from `17.5 s` to `15.8 s`, with output
  byte-identical to before.
- **Signal ops, clustering & view caching:** precomputed FIR tap spectra/vector tables, skipped
  zero-phase IIR intermediate transposes, fused KS4 detection pooling & compact subtree bimodality,
  cropped SI windows and kept `f32` ML weights on device, and added a resumable mmapped minmax
  cache with flat GPU workspaces and unified block caching.

### Fixed

- **CUDA `nvidia` container runtime:** installed `cuda-nvcc` (`libdevice.10.bc`) and set
  `CUDA_PATH=/usr/local/cuda` in `deploy/Containerfile`, and copied all `dspk-app-web` loader/font
  assets into `/usr/share/dspk/web/`.
- **Serve & views:** fixed multi-source switching overriding active sources in `dspk serve`,
  prevented identical concurrent view chains from cancelling each other, and moved **Similar units**
  into its own column in Curation.

## 0.0.12 — 2026-11-17

### Added

- **Curation in the browser.** The viewer (GitHub Pages) opens a `.sorting.zarr` (or a Phy
  folder's files) over the open recording and curates it there: every view, label, merge and
  split, computed on the page's CPU threads (`dspk-synapse` builds for wasm32; Polars stays out of
  the browser, behind the new `table` feature). A page has no disk: **Save** downloads
  `dspk-curation.json`, to put into the `.sorting.zarr`.
- **The container's page sorts and curates on the server.** Servers take plugins
  (`dspk_stream::ServerPlugin`, `PluginCall` / `PluginReply` in the protocol); `dspk serve`
  registers Synapse's: the page's Sorting lists and runs the server's sorters, and Curation's
  waveforms and features are computed on the server's recording, from the signal as the page's
  view processes it, with the page's edits; the curation is saved on the server. A sort run again
  is kept beside the first under the next free name (`…-2.sorting.zarr`).
- **Phy's missing views** in Curation: feature grid, firing rate, unit scatter (click a unit),
  amplitude histogram. The views' charts are made in `dspk-synapse` (`curation::charts`,
  `curation::views`), so the app, the page and a server draw the same thing.
- **Split and Unmerge in Curation:** a lasso on the features or amplitude view marks the lead
  unit's spikes (every spike of the unit, read and projected as the view draws them, not only
  those shown) and **Split** separates them; **Unmerge** takes a merged unit apart, its units back
  with their spikes and labels (`CurationOp::Unmerge`: a log with one reads in 0.0.12 and later).
- **Sorts are named with when they start** (`rec.kilosort4.0-20s.20261117-2032.sorting.zarr`),
  and running the same sorter over the same part again asks first: run it again (kept beside it)
  or open that run.
- **One GPU, several uses** (`dspk_core::lease`): a sort on a server takes the GPU alone (views
  in progress finish, what they keep is released, views are processed on the CPU until it ends);
  no sort starts beside a live session; a sort that still runs out of GPU memory says so.
  `dspk_core::compute::release_device_memory` hands unused pool memory back (`dspk serve` does
  after Curation's read).
- **The curation log says when, where and by whom:** each edit has `at` (UTC), `via` (`desktop`,
  `page`) and `by`; the file has `saved_at` and `written_by`, and keeps the edits undone (redo
  after a restart). Older logs read as before.
- **People** (title bar, Settings → People): who works in the app, or a guest. Their name goes on
  what they save (curation edits, a session's experimenters); a guest's on nothing. Nothing about
  what a person does is recorded: **Analytics → This session** lists what the session made, in
  memory, until the app closes. Needs kitchen 0.0.7.
- **Session and subject metadata, in NWB's terms** (a recording's Metadata card): identifier,
  description, start time, experimenters, lab, institution, experiment, keywords, and the
  subject. Read from the data where it says (NWB-Zarr files, SpikeGLX's `fileCreateTime`); the
  rest typed and kept in `<rec>.dspk.zarr` (`dspk_session::session_meta`). `dspk convert …
  --session <recording>` writes them into an NWB output (`dspk_session::derived::session_meta::write_nwb_zarr`).
- **A record of each pipeline run:** `<output>.run.json` beside the re-runnable
  `.pipeline.json`: times, version, runtime and mode, each input's size and modified time, what
  was written, bytes and stage times.
- **The server's audit log** gains `at` on every line, each job's end (outcome, output, duration)
  and each file a plugin writes (a curation saved).
- **Install sorters from the app** (Sorting); the app finds `dspk-cli-sorter` as the command line
  does (beside the program, then the data folder).
- **WAV recordings** (`dspk_io`): 8-, 16-, 24- and 32-bit PCM and float, on the desktop, a server
  and in the viewer (`SampleFormat::U8`, `I24`; and `F16` for float16 samples).
- **Pipeline nodes take their parameters on the canvas** (dragged or typed), and every operation
  has help: its documentation, or its implementation and kernel.
- **Real time (opt-in, the `device` and `live` features):** `dspk-device` runs next to a sensor
  (generator, file replay, TCP / UDP / Unix-socket sources), runs a chain of live ops block by
  block (forward filters, CAR / CMR, FIR, median, Teager-Kaiser, Gaussian smoothing, crossings),
  records `raw.zarr` with a session log, and serves taps and live views over QUIC (the
  `dspk-live/1` protocol: control separate from data, one director, pairing codes, clock
  reports). `dspk device …` directs one; the app's **File → Devices…** shows its state and a
  tap. A plain build is unchanged.
  - **Explore's live mode:** *Open in Explore* on a device's source or tap shows the run in
    progress in Explore's plots, following its newest data; scrolling back leaves the head while
    the run goes on, **● Live** returns to it. Views are asked of the device (its ring, its
    recording, or its overview).
  - **Overviews built as blocks arrive** (`dspk_io::live::overview`): a view zoomed out over a
    long run is answered from min / max columns at once.
  - **The app connects again by itself** after a lost connection; what it missed is read from the
    device's ring or recording, so plots have no hole (tested: a client away mid-run reads every
    sample back).
  - On a run in progress, **Add op** offers live ops only (zero-phase filters as their forward
    form; the others greyed), and **Send to the device as its chain** configures the device with
    a view's ops, with the chain's delay or the device's refusals.
  - `dspk_stream::live::TapTransport`: taps' endpoints by URI scheme, QUIC first, so another
    transport can be added without changing frames or rules.
  - A device holds the GPU's **Live lease** while its chain runs (no sort starts beside it), its
    buffers allocated once at warm-up, apart from the pools.

### Changed

- **The viewer works on small screens:** menus no longer push the page wider than the phone; the
  Pipeline's side panels float over the canvas below 760 px; its tool bar steps aside of the
  canvas' buttons.
- **Tabs:** Explore · Pipeline · Sorting · Curation · Analytics.
- **kitchen 0.0.7** (`kitchen-ui`, `kitchen-shell`).
- Synthetic recordings live in `dspk-core` (`dspk_synapse::io::synthetic` re-exports them);
  `SyntheticParams` gained spike rate and amplitude and a sine.
- The docs site's landing page has **Try it in your browser**, beside the header's **Viewer**.

### Fixed

- A client paired without `--control` could save a curation on a server: refused now, and the
  refusal says how to pair with control.
- A large WAV hung while opening; NWB files were offered as recordings to open.

## 0.0.11 — 2026-11-16

### Added

- **Two new crates on crates.io:** `dspk-session` (the session document and the derived store
  next to a recording) and `dspk-table` (one Polars for every crate).

- **The app in the browser, on its own** (GitHub Pages, `/dsp-kitchen/viewer/`): with no server
  behind the page, the app starts its engine in a worker of its own (`dspk-engine-web`: a
  single-thread module that owns the browser's WebGPU) and talks to it with the same requests as
  `dspk serve` (`dspk_stream::worker_client`, a third `Link`). *Open files…* hands it a `.bin` and
  its `.meta` (dspk's JSON layout; SpikeGLX next), read in pieces in the worker, so nothing is
  copied whole; a view's ops run on WebGPU (views only without it, said in the status line;
  whitening not yet). A service worker of the page (`isolate-sw.js`) makes it cross-origin
  isolated where the host sends no headers, so the page draws on threads there too.
  **Zarr recordings** (`.zarr` folders: zstd, Blosc-LZ4, gzip, sharded) open in the viewer too,
  read by chunk (`dspk_io::ZarrRecording::from_store` over `dspk_io::ByteSourceStore`; dspk-io's
  new `zarr-read` feature needs no file system; zarrs' C codecs compiled for wasm32 by clang).
  **Open folder…** hands the engine every file of a folder (its recordings listed by the same
  browser as a server's; one recording opens directly); **Open files…** picks them by hand. The
  page learns whether `dspk serve` sent it from `./dspk-serve.json` (the build ships
  `{"server": null}`), so a page on its own never asks for a pairing code.
- **Reading the device back without blocking:** `dspk_ops::core::buffer::{download_async,
  download_prefix_async}`, `Preview::warm_async` and `ProcessedSignal::warm_view_async`
  (dspk-pipeline): a browser hands back a WebGPU result only asynchronously. In a browser the
  device is opened with `dspk_core::compute::open_browser_gpu`.
- **`dspk_stream::engine`:** what a server does with a recording (`OpenRecording`, the view
  checks, `answer_view`), without a network or an async runtime, so `dspk serve` and the
  browser's engine answer a view with one code path.
- **`dspk_io::ByteSource`:** a raw recording read through bytes at an offset
  (`RawRecording::from_source`), where a file cannot be mapped.

- **The app in the browser, from the image:** `ghcr.io/neuro-kitchen/dspk` serves the web app
  (`-p 127.0.0.1:50052:50052`, then `http://localhost:50052`); the page draws, the server
  computes. Built by `app/dspk-app-web/build.sh` (nightly Rust, pinned) into `dist/`: one page
  whose loader checks the browser before downloading the app (hardware drawing, WebGPU or WebGL2,
  threads) and refuses to start in software drawing, saying how to turn the GPU on; no `?threads`
  switch any more. `dspk serve --web-plain-http` serves plain HTTP off loopback (a container's
  port published to the host's loopback, or behind a proxy).
- **`dspk serve --web` sends Brotli-compressed files** (`<file>.br`) to browsers that accept them,
  with ETags (a reload downloads nothing unchanged).

- **A notebook for Google Colab** (`playground/11_colab/dspk_neuropixels.ipynb`): installs `dspk`
  from PyPI, downloads Kilosort4's test recording, cleans it on the GPU, sorts it with dspk's
  Kilosort4 and plots the units. Nothing to install on your own computer.
- **`settings.toml` and `keybindings.toml`** in the app's folder (`~/.config/dspk-app/`): two
  files to edit by hand. `settings.toml` holds the look, what opens at start, the compute runtime
  and where fetched results go; the Settings screen writes the same file and keeps its comments,
  and an edit made outside is applied while the app runs (the runtime at the next start).
  `keybindings.toml` gives a key, or a list of keys, to each command, in sections: `[plot]` (the
  time views), `[commands]` (every command of the menus and the search, by its id) and
  `[curation]`; `""` removes a binding; it is read when the app starts. Both are written with
  every default the first time, and a line that is not understood keeps its default and is named
  in the status line. `workbench.json` keeps what the app itself remembers (recent files, layout).
- **Phy folders in Curation.** *Attach sorting…* takes a Phy / Kilosort folder: it is imported
  once as `<folder>.sorting.zarr` next to it, which stays the working format. *To Phy* in Curation
  writes the curated sorting back as phy's own save does (`spike_clusters.npy`,
  `cluster_group.tsv`, `cluster_info.tsv`, originals kept as `.bak`), into the folder it came
  from or one you pick, so the folder stays valid in phy. In the library:
  `dspk_synapse::curation::phy::{import_phy, export_phy}`; on the command line:
  `dspk convert <x.sorting.zarr> <phy folder> --curated`.
- **`dspk serve --web <folder>`: an endpoint for browsers** (`dspk_stream::transport::web`):
  `--web-bind` (default 127.0.0.1:50052) serves the web app's folder and a WebSocket that carries
  the same requests as a QUIC session (views, files, opening a recording, jobs). A page signs in
  with a pairing code and keeps a token, which is a client in the same registry (`dspk clients
  list`, `revoke`). The live signal and downloads are not offered to browsers yet. The web app
  itself is not published yet.
  - **No browser warning on your own computer:** on a loopback address the endpoint is plain
    HTTP, which browsers count as secure (reach a cluster the same way through
    `ssh -L 50052:127.0.0.1:50052`). On other addresses it is HTTPS: `--certificate` and
    `--private-key` now apply to it, else the server's own certificate (a browser warns). Plain
    HTTP is never served off loopback. See the new docs page *The endpoint for browsers*.
- **Views processed on the server, for clients that cannot compute** (a page): a view request
  may carry the view's processing steps (`ViewRequest.processing`: its channels and its enabled
  ops as pipeline nodes); the server runs them on its device with the code of the app's preview
  and answers the processed view, keeping the last four chains of each open recording. In
  `dspk-stream` this is the trait `ViewProcessor` (set with `OpenRecording::with_processor`); the
  command line implements it with `dspk-pipeline`. A request without it is answered as before.
- **Pairing with a short code, in `dspk-stream`** (`transport::pairing`, as lucem): the server
  makes a one-time code such as `42-8317-2956` (10 minutes, 3 tries); both sides prove they know
  it without sending it (SPAKE2), the computer makes its own key pair and the server issues its
  certificate. The exchange is steps over plain messages, with no transport in it.
- **`dspk pair <host:port> <code>`**: a computer gets its identity file from a server with a
  code, no file to hand over. On the server: `dspk serve --pair` shows a code at start
  (`--pair-control` to let that computer run jobs), `dspk clients pair` makes one for a running
  server, `dspk clients codes` lists the live ones without their secrets (`--cancel <id|all>`).
  A computer without a certificate can connect only to pair, unless `--allow-anonymous`.

### Fixed

- **The viewer no longer freezes on a large recording:** its overview is built in pieces between
  requests (as `dspk serve` builds it), not all at open; the page shows "Opening …" meanwhile.
- **The viewer offers only what it can open:** a `.zarr` is a recording when it holds dspk's
  `/traces` array (NWB, `.sorting.zarr`, `.epochs.zarr` are listed, not offered; NWB says it opens
  in the desktop app or the container for now). A page on its own titles its list "Open a
  recording" and offers no Fetch. In Chrome and Edge the folder is picked with the File System
  Access API (a "view files" permission, not Chrome's "upload" prompt of the file input, which
  other browsers keep).

- **On a page, "Open recording…" (Ctrl+O) and "Open folder…" no longer fail with "File dialog
  failed"**: they open the server's recordings, or (a page on its own) pick files for the engine.
  Buttons that need the system's file dialog (channel-map import / export, Attach sorting, To
  Phy, Settings' browse) are disabled there with a tooltip saying why.
- A refused view (outside the recording, too large) is refused as a request again, not as the
  envelope's error (regression of the engine move, caught by the tests).

- **A view processed on the server held up the recording's other views** while its chain was
  made (a whitening fitted: seconds): each chain is now made in a slot of its own, once, outside
  the lock; a chain that failed is tried again rather than kept.
- **A remap's channel-map file named in a view processed on the server** is read from the
  recording's folder (it was read from nowhere, so only inline maps worked).

### Changed

- **One way to make a processed block, everywhere:** `Preview::warm_async` (dspk-pipeline) makes
  every preview block, reading the device back asynchronously; the desktop's synchronous reads
  wait on it (CubeCL's `block_on`; in a browser an error rather than a hang), `dspk serve` warms
  a processed view asynchronously before answering it (`ViewProcessor::warm`,
  `dspk_stream::engine::warm_view`), the browser's engine awaits it. Sources without stored
  reads (float64) go through the same path as float32 scaled on the host. The chains a client
  asked for are kept by `dspk_pipeline::processed::ProcessedChains`, shared by the server's and
  the engine's processors. Preview tests pass on wgpu, CUDA and CPU.
- **A page's status bar says where its processing happens** ("on the server … (wgpu)", "on
  this browser's GPU", or "views only: why") instead of "no compute device"; the server tells
  the page its runtime (`WebWelcome.runtime`).

- **One app for the desktop and the browser.** What differs by target is in one place,
  `dspk_app_core::platform` (threads, locks on the UI thread, the title bar's label, local files,
  servers), as Kotlin Multiplatform's `expect` / `actual`; the rest of the app has no `cfg` of its
  own. `dspk-app-web` is an entry point only.
- **One remote client for every connection** (`dspk_stream::remote`): `RemoteSignal` and
  `RemoteSource` read through a `Link`, a QUIC session on a computer (`SessionLink`) or the page's
  WebSocket in a browser (`dspk_stream::web_client`, which also holds the page's side of pairing).
  `RemoteSignal::processed` asks the server for a view's processing (for a client that does not
  compute). `MAX_VIEW_VALUES` / `MAX_VIEW_COLUMNS` moved to `dspk_stream::protocol`.
- **Code moved out of the app and the command line** into the libraries: `dspk_view::StoredSignal`
  (a recording with a pyramid built elsewhere; was the server's own copy),
  `ProcessedSignal::of_json_ops` (dspk-pipeline), `dspk_synapse::curation::split::{inside,
  spikes_in_polygon}` (the lasso) and `dspk_synapse::curation::phy::export_target` (where *To Phy*
  writes).

- **The preview of a view's processing lives in `dspk-pipeline`** (feature `view`):
  `dspk_pipeline::processed::{ProcessedSignal, PreviewSource}` and
  `dspk_pipeline::preview::{view_plan, ViewPlan}` moved out of the app, so the server and the app
  run one code path. `ProcessedSignal::of_ops` builds one from a view's ops, fitting whitenings.
- **`dspk_stream::pair`** holds the pairing messages and a client's side of the exchange
  (`transport::pairing` keeps the server's side and re-exports them).

- **New crate `dspk-session`** (`engine/dspk-session`): the session document, its commands and
  their pure `apply`, the graph (sources → operations → views → writes), recipes, the timeline and
  epochs. It was the `domain` module of `dspk-app-core`; nothing in it depended on the UI. The app
  imports it, and the command line, Python or an agent can now use the same document.
  `dspk_app_core::domain` is gone: use `dspk_session`.
- **The curation log is `dspk-curation.json`** (it was `curation.json`, inside the `.sorting.zarr`):
  phy and SpikeInterface keep merge proposals in a `curation.json` of another format. A log under
  the earlier name is still read and is renamed at the next save; a `curation.json` that is not
  dspk's is left alone.
- **Curation is in `dspk-synapse`** (`dspk_synapse::curation`): the sorting as the views use it
  (spikes indexed by time, extents, waveforms from windows of the recording, PCA, amplitudes,
  comparison of two sortings), the log of edits and applying it, and similar units. It was in the
  app's plugin, so only the app could use it.
- **The live preview's device code is in `dspk-pipeline`** (`dspk_pipeline::preview::Preview`): a
  chain of operations run on the device window by window with its settling halo, the processed
  block cached. It was inside the app; the app keeps the part that belongs to a view (what to draw
  raw, folding samples into columns).
- **What is saved next to a recording is `dspk-session`'s** (`dspk_session::derived`): the
  `<recording>.dspk.zarr` store, its epochs and its event sets were read and written by the app.
- **New crate `dspk-table`** (`crates/dspk-table`): tables as Polars data frames for every crate.
  It is the one crate that depends on Polars (re-exported as `dspk_table::polars` and
  `dspk_table::prelude`), with Parquet in and out and the sorted, filtered row order the views ask
  for. `dspk-pipeline` writes its events tables through it; `events_frame` returns the same frame.

### Fixed

- **"Building overview" no longer stays on screen for a recording on a server** whose overview
  was already complete: the client told its listeners only from its polling, which starts after
  an incomplete answer.

- `dspk-app --version` and the Python package's `dspk --version` print the version (both refused the
  flag).


## 0.0.10 — 2026-11-12

### Performance

- **Kilosort4 / EMUsort: 34 % faster on the Kilosort4 sample** (CUDA, RTX 2070, warm: 13.4 s →
  8.9 s; EMUsort on 600 s of HD-EMG: 36.2 s → 33.3 s), with the same units (93 % of the good units
  match the earlier run at ≥ 0.9; agreement with upstream's saved results unchanged).
  - The k-means++ seeding of the graph clustering scores its trials with one unit per point:
    coalesced reads, every point read once for all trials, the sums reduced per cube (before: one
    unit per trial and block of 16 points, reads 16 apart, each point read once per trial). Seeding
    200 seeds of 1 416 points × 102 features: 76 → 11 ms; the two clustering stages 3.1 → 1.1 s and
    2.3 → 0.7 s.
  - The global merges compute every pair's similarity once and, after a merge, only the merged
    unit's row and column; before, the pool's whole matrix was recomputed for every unit and every
    merge and only one row used (1.6 → 0.6 s).

### Fixed

- **Explore shows the chain built in the Pipeline at once.** Explore's views kept the session view
  they opened with, so a chain built on the canvas (or picked there with Show, or by an agent) was
  drawn only after the app started again. The active view now shows in Explore: every view of its
  recording that drew it unprocessed follows (traces and heatmap together), and the focused one;
  the empty view the recording opened with leaves the session. A chain edited in the Pipeline
  becomes the active one while the active one holds no work.

### Added

- **Kilosort4's drift correction** (`dspk_sorter_kilosort::drift`), on by default as upstream
  (rigid, `--nblocks 1`; `0` turns it off, more corrects blocks along the shank): the universal-
  template spikes of every window give per-batch fingerprints (depth × log amplitude), aligned to
  each other and smoothed; the later passes are corrected on the device by kriging interpolation
  after whitening, one shift per channel crossing per window. On the Kilosort4 sample it matches
  upstream's `dshift` (within ±0.5 µm, the same in 19 of 23 batches); it costs one more detection
  pass (3.4 s there), as upstream. Off for EMUsort, as its configs. The drift is printed and saved
  with the sorting (`SortingOutput::drift`).
- Kilosort4's other missing settings: `--invert-sign`, `--artifact-threshold` (windows holding a
  whitened value at or above it are zeroed; upstream compares raw units, here σ, so one value fits
  every recording), and for every sorter `--bad-channels` (left out of the data and the probe) and
  `--keep-good-only` (as SpikeInterface's).
- Kilosort4 learns its universal templates again on the drift-corrected windows, as upstream's
  second detection: on the Kilosort4 sample, agreement of the good units with upstream's saved
  results rises from a median 0.810 to 0.867.
- Drift checked on a second recording (IBL Neuropixels, 100 s): the per-batch drift matches
  upstream Kilosort 4.1.7's (40 of 50 batches identical, at most 0.5 µm apart, r = 0.90), sorted
  in 27 s against upstream's 165 s on the same GPU.

### Fixed

- Kilosort4's template centres take their contacts from their own shank (a centre near the edge
  of closely spaced shanks mixed them; upstream fixed the same in v4.0.22). A shank with fewer
  contacts than `nearest_chans` is filled from the nearest of the others.

- **e-means** (`dspk_synapse::sorting::emeans`): mini-batch k-means whose centres follow an
  exponential moving average of the batches' counts and sums, the step annealed on a cosine, the
  batch size and step from fitted scaling laws, dead clusters revived by splitting (Bessa et al.,
  arXiv:2611.09501; constants and details as the authors' faiss reference). The whole run stays on
  the device: the epoch's shuffle is a keyed permutation computed per point, the batch
  assignments and sums, the EMA update and the closing means are kernels; per batch only scalar
  arguments cross. Same result type as k-means. Against k-means (k-means++, 10 restarts) on wgpu:
  6× faster at n 50k / k 6, 31× at n 200k / k 64, 191× at n 500k / k 256, inertia within 0.21 %.
  With few, well-separated clusters, random starts can merge two (the reference does the same),
  so small `k` should start from k-means++.
- **Kilosort4 / EMUsort: `--template-clustering emeans`** learns the universal templates with
  e-means (k-means++ start) instead of k-means. **e-means is the default** (in the app too);
  `--template-clustering kmeans` gives Kilosort4's k-means with 10 restarts.

### Changed

- kitchen-ui and kitchen-shell 0.0.3 come from crates.io (the same code as the v0.0.3 tag), so
  `dspk-app-core` can be published again.

- The kitchen crates (git, tag v0.0.3) carry their version too, so cargo-deny no longer reads them
  as wildcard dependencies of `dspk-app-core`.

- **App: lumen's greys in the plots.** The dark plots' background, grid, baselines and labels are
  lumen's neutrals (#161616 like lumen's image area, #222222, #2a2a2a, muted grey) instead of a
  blue-black; the heatmap starts from the same background; the light plots' greys lose their
  blue tint. Channel colours, markers and the playhead are unchanged.
- **App: lumen's surfaces.** Every pane is one flat panel (the panel colour at the root of each
  panel: Inspector, Channels, Timeline, Processing, the plugin panels, Epochs, the docked Pipeline,
  Curation's views), so the dock's darker fill no longer shows through; sections are a title and
  their rows, without a box or a lighter fill (Inspector, Processing, Pipeline, Sorting). Wells stay
  only under drawn data (traces, heatmaps, plots).
- **App: the compute device in the status bar** (as lumen's): the runtime chosen in Settings, else
  wgpu, with the adapter wgpu opens (the discrete GPU first: "GPU · Vulkan · NVIDIA GeForce RTX
  2070 …"), and "working" while a job runs. Settings › Compute names it and every adapter wgpu found.
- App: named **dsp-kitchen** in its menu, window title and About (was "DSP App").
- **App: kitchen-shell's frame, as lumen's.** The title bar (the dsp-kitchen menu, Help, the
  workspaces, the recording, where the app runs, the panel toggles, the theme), the workspace's
  menu row, the status bar (status line, every job with its cancel button, the frame's numbers,
  CPU and memory), Settings, the search and the window frame (rounded while it floats, resized
  from its edge) are kitchen-shell's (kitchen v0.0.3), shared with lumen.
- **App: every action is a command** of one registry (`commands.rs` and the Pipeline's own):
  id, title, icon, what it does, group, key, when it can run and why not, and the JSON Schema of
  its arguments. The menus, the keys, the search (Ctrl+K; F3 for the operations) and, next, an
  agent's tools come from that one list; an entry that cannot run is greyed with the reason.
  Recent files and recipes are menu entries made when the menu opens.
- App: the Pipeline's menus (File, Edit, a menu per kind of operation, View) sit in the frame's
  menu row; docked in Explore, its own bar draws the same menus.
- App: Settings has the frame's Appearance (theme, accent, text size) first, then Display (a
  theme that follows the system, dark plots), Compute, Start, Servers, Results and About.
  Keyboard & mouse (F1), About and Open from server show over the frame.
- App: a job is listed in the frame's status bar too; its cancel button stops it.
- The search palette of our own is gone (the frame's search replaces it).
- Dependencies: kitchen-ui and kitchen-shell from kitchen's v0.0.3 tag (one revision for both:
  kitchen-shell uses kitchen-ui by path); cargo-deny allows that git repository.

- **App: the shared neuro-kitchen look** (kitchen-ui, as lumen): plain grey neutrals, lime accent,
  15 px text; the workspaces' rails, panels, views and strips are rounded cards on the chrome, with
  no lines between them; the window has no outline or shadow margin around it. Widgets (dropdowns,
  sections, rows, empty states) and the parameter editor come from kitchen-ui; section titles are
  capitals, and in a narrow panel a control drops under its label instead of cutting it.
- App: the status bar shows where the app runs ("This computer", at its left, as VS Code's remote
  indicator), and this computer's CPU and memory at its right.
- kitchen-ui 0.0.2 (released 2026-11-12): code, diff and text views and the chat pane available;
  nothing in the app changed for it.
- Dependencies: cubecl 0.11.4, flate2 1.1.11, prost 0.14.5, rustls-pki-types 1.16.0, rfd 0.18.0,
  toml 1.2.1 (the newest of each).
- App: paths show only their last two parts (`…/folder/file`) in messages, errors, file details,
  recent lists and Settings.

### Added

- App: **Settings → Appearance → Accent**: lime, a suggested colour or any colour, kept readable in
  both themes.

## 0.0.9 — 2026-11-09

### Added

- **Install what you need**: `pip install dspk` is the core; `dspk[synapse]` adds electrophysiology and
  the neural formats, `dspk[app]` the desktop app, `dspk[all]` both. `import dspk.synapse` without
  it says what to install. **Breaking**: `pip install dspk` no longer includes Synapse.
- **`dspk autotune`**, `dspk.runtime.autotune()` and **File → Tune this device**: tune a device
  ahead of time, so first runs and previews don't stop to benchmark.
- **HIP (AMD) runtime** in the Linux wheels and sorter build. Compiled in, but untested: no AMD GPU.
- `dspk.app.open(path)`, and a `dspk` command from the Python package (`sorters`, `app`, `autotune`).
- `dspk.io.open` opens NWB, SpikeGLX and mtscomp files when Synapse is installed.
- Sorter benchmarks run the current sorter program, and the Validation pages are re-measured. The Zarr
  codec comparison and 24 screens of the app are in the docs.
- **[Documentation](https://neuro-kitchen.github.io/dsp-kitchen/)**: Learn (get started, concepts,
  Python, a course generated from the playground), the App, Operations, Deploy, GPU lessons,
  Validation, Extend, a Lab notebook and the Synapse plugin's guides and sorter pages. CLI, sorter
  settings and pipeline-spec references are generated from the programs.
- Release notes on GitHub come from this file.

### Changed

- App, on Linux: **Open file…** (Ctrl+O) and **Open folder…** (Ctrl+Shift+O) are separate, because the
  desktop's dialog shows either files or folders; the Add actions ask which.

### Fixed

- CUDA: sorters panicked at a channel count not divisible by 16 (a buffer read back with its padding).
- Programs could hang or crash at exit in NVIDIA's Vulkan teardown, with all work already done. The
  sorter and `dspk` programs now skip the teardown; Python and the app limit it to 10 s.
- App: choosing a view's tab selects that view, so the Inspector follows it.

## 0.0.8 — 2026-11-07

### Added

- **Documentation site** (`docs/`, Starlight): entry points by purpose as header tabs (Learn, App,
  Operations, Reference, Plugins, More), each with its own sidebar of small chapters; Synapse as
  the first plugin.
- **Python API reference**, generated from the package's source and stubs (no build needed): one
  page per module, numpy style. Every public function and class has Parameters, Returns, Raises
  and Examples; the examples run as doctests on the CPU. Defaults are shown with their values;
  pipeline specs and channel maps in JSON and TOML tabs.
- **`dspk.custom`**: your own Python functions over a recording, window by window (`measure`,
  `transform` with a halo, `apply`, `write` to Zarr; the next window is read on another thread).
  **`dspk.io.ZarrWriter`** writes a store block by block.
- **`dspk.remote`**: a client of `dspk serve` (`Session`: info, files, open a recording read on
  the server, sort / status / wait / stop / logs, fetch; mutual TLS with the enrolled identity).
- **Python `dspk.synapse`**: `clustering` (kmeans, hdbscan, gmm with BIC, density_peaks,
  kde_merge, subsample_peaks), `matching` (template_similarity, suggest_merges,
  matching_pursuit), `spatial` (localize with four methods, drift).
- **Spike locations from the streaming detector** (`locate`; `dspk detect --locate`,
  `detect_recording(locate=True)`): every spike's centre of mass over its K neighbours.
- **Pipeline ops**: `laplacian` (surface Laplacian of an electrode grid), `whiten` (global ZCA
  fitted before the run), per-sample `rectify`, `square`, `sqrt`, `log10`; also as
  `dspk.ops.stage` stages.
- **App**: Add view or container (Rerun-style: tabs, horizontal, vertical, grid; traces, heatmap,
  raster), keyboard-driven; one Inspector for the focused view; views bound to session views and
  named by their source; the Pipeline's Channels family (remap tables, map files in TOML or JSON),
  remaps anywhere in a view's chain previewed as the pipeline runs them; the full operation
  catalog in Explore's Add op; whitening fitted in the background; an Analytics workspace tab
  (placeholder).
- **Playground**: chapters 08 (detection) and 09 (sorting a Neuropixels recording).

### Changed

- The Python stubs state every constant's value, so editors and the docs show defaults, not only
  names.
- A spatial stage made for another channel count is an error with the reason (was a panic).
- IIR autotune benchmarks at most 2^20 steps; pinned passes split time into blocks by channel
  count. App previews never stop to autotune.

### Fixed

- App: views closed or switched to another source no longer leave source and view nodes in the
  Pipeline; icons used by Add view and the Channels family are bundled (a test checks every icon
  the sources name).
- App: a preview read by a branch computes only what it asks for (no slack growing per level).

## 0.0.7 — 2026-11-06

### Changed (breaking)

- **dspk-synapse: one way to call every operation** (`.tasks/30`). Names start with their verb;
  functions on device buffers start with `execute_`; data comes first with its shape, then
  `sample_rate`, then one settings struct; spike times are samples.
  - Renamed: `isi_histogram`, `refractory_stats`, `acg_refractory`, `ccg_refractory`,
    `composite_score`, `sort_composite_score`, `firing_range` → `compute_*`; `kmeans` /
    `hdbscan` → `cluster_kmeans` / `cluster_hdbscan`; `kmeans_points*`, `hdbscan_points*`,
    `cluster_sums`, `bipartite_clustering`, `nearest_neighbours` → `execute_*`;
    `detect_spikes_multichannel` / `_with_sigma` → `detect_spikes_threshold` / `_with_sigma`;
    `extract_snippets_multichannel` / `extract_snippet_batch_multichannel` → `extract_snippets` /
    `extract_snippet_batch`; `compute_neo_energy_1d` → `compute_neo_energy`;
    `haar_dwt_multilevel_1d` → `compute_haar_dwt`; `deduplicate_spikes_spatial_gpu` →
    `deduplicate_spikes_spatial_device`.
  - Settings structs: detectors take `(data, channels, samples, sample_rate, &settings)` with
    `ThresholdSpikeDetector` / `NeoSpikeDetector` / `MatchedFilterSpikeDetector` (refractory in
    ms); `MatchingPursuitMatcher` and `GridConvolutionLocalizer` are their functions' settings;
    new `HdbscanOptions` (replaces `cluster_hdbscan_allow_single`), `DensityPeaksOptions`
    (replaces `cluster_density_peaks_capped`), `KdeMergeOptions`, `AmplitudeCutoffOptions`
    (replaces `compute_amplitude_cutoff_with`), `PsthOptions`, `MepOptions`, `DriftOptions`,
    `SnippetOptions`.
  - Samples, not seconds: `compute_psth`, `compute_instantaneous_firing_rate`,
    `estimate_rigid_drift`, `estimate_nonrigid_drift` take spike samples and `sample_rate`;
    `compute_isi_violations` takes the recording's total samples.
  - Device kernels (`*_kernel`) are no longer public (sorting's stay, hidden, for the sorter crates).
- The kernel benchmarks moved from the crates' `tests/` into `benchmarks/kernels` (crate
  `dspk-benchmarks`; the Kilosort ones in `dspk-benchmarks-sorters`, GPL-3.0); every benchmark
  writes a JSON record.
- dspk-app starts on the start screen; reopening the last recording is a setting (off by default).

### Added

- **Channel maps as pairs** (`[remap] base`, `pairs = [{ from, to, name }]`, TOML or JSON):
  `dspk_core::ChannelMap` (compose, check), `RemappedSource`, `dspk_io::read_channel_map`.
  Pipeline node `remap`: right after `read` it folds into the read; between processing nodes it
  reorders on the device (`PipelineStage::ReorderChannels`); before `write` it may drop channels
  (gathered on the device, per branch). Zarr outputs keep channel names.
- `dspk_ops::core::layout::execute_gather_channels`.
- Probe files: probeinterface and Kilosort 4 probe JSON read as a channel map plus geometry
  (`.json` only); `SensorLayout::remap`, `depth_order`. CLI: `sort` / `detect`
  `--probe-file`, `--channel-map`; `dspk probe --file … --write-map …`.
- **Python:** `dspk.synapse` — `io` (`Probe`, `Sorting`: Phy / `.sorting.zarr` / NWB units),
  `metrics` (22 unit and train metrics, correlograms, PSTH, stimulus averages, sorting
  comparison), `detection` (threshold, NEO, matched filter, dedup, `detect_recording`),
  `extraction` (snippets), `features` (morphology, Haar wavelet, conduction velocity);
  `dspk.ops.layout` (channel maps, `remap`, `gather_channels`), `stage.reorder_channels` /
  `stage.remap`; branched pipeline specs run from Python.
- Branched pipeline specs compute the stages all branches start with once per window.
- dspk-app: servers in Settings (Ctrl+,), Open from server (browse, open recordings remotely,
  fetch), recordings on servers as `dspk://` paths sorted on the server; the Pipeline canvas
  shows the path of a node on hover and each node's run status; recipes as group cards; recent
  entries removable.
- dspk-stream: `RemoteSource` / `RemoteSignal` (a server's recording read like a local one);
  stopped or failed jobs remove their partial output; `dspk serve --runtime`.
- `deploy/smoke-test.sh` (the server image end to end with Podman).
- `plating` (the figures' look, a synthetic recording with known components, the benchmark JSON);
  the playground rebuilt as a course in chapters (01 basics … 07 channels, 10 remote), each
  script with its committed figure.

### Fixed

- dspk-app: adding plot views in Curation no longer panics.
- Python: branched specs (one read, several writes) were refused.

### Security

- `dspk serve` refuses `probe-file` and `channel-map` as job parameters (paths a client could point
  outside the data root).

## 0.0.6 — 2026-11-06

### Security

- **dspk-stream: only enrolled clients connect (mutual TLS).** A server keeps its own
  certificate authority (`Authority`: CA key mode 0600, `clients.json`) and lets in only clients
  holding a certificate it issued and has not revoked (checked at every connection);
  `--allow-anonymous` adds read-only access without one, with a warning. `dspk clients enroll
  <name> [--control]` writes a client's identity file (its certificate and key, and the
  authority, mode 0600); `dspk clients revoke <name>`, `dspk clients list`; `dspk receive
  --identity <file>`. Changed API: `Server::accept` returns the connection and its `Peer` (name,
  permission); new `server_config_with_clients`, `client_config_with`, `ClientIdentity`,
  `ServerTrust::from_identity`.
- dspk-stream: a client could make a server allocate without bound (a view of any width or with
  repeated channels, many such requests at once, unlimited connections, 64 MiB messages). Views
  are now checked (`checked_view`: channels in range and once, at most 65,536 columns and 8 Mi
  values), client messages are limited to 64 KiB, each client to 8 requests at once, servers to
  32 clients (`Server::with_max_connections`, `dspk serve --max-clients`), idle connections close
  after 30 s, and a client proves its address (QUIC Retry) before any handshake work.
- `dspk serve` stops on SIGTERM (container and service managers), not only Ctrl+C.
- Supply chain: `cargo-deny` (`deny.toml`: no known vulnerability, no yanked crate, allowed
  licences only, crates.io only) on every pull request, weekly, and before every release.

### Changed

- **dspk-stream protocol 2** (ALPN `dspk-stream/2`; version 1 peers are refused): the hello is
  answered with `ServerInfo` (server, the client's name and permission, device state, files);
  requests (views, `ListFiles`, `Open`) are `Request` → `Response` on streams of their own;
  refusals come back as `StreamError::Server`. A server can serve the recordings under a data
  root (`files::DataRoot`: absolute paths, `..`, hidden files and links out of it refused;
  `RecordingOpener`, `Device`, `serve_session`), each client opening its own;
  `Session::recording()` replaces `info()`, with `list_files` and `open`.
  `dspk serve --data <dir>`, `dspk receive --open <path>`. Identity files and keys
  (`*.dspk-identity.pem`, `*.key`) are never listed or served.

### Added (server jobs)

- **Sorts on a server.** A control client configures a job (`Configure`: sorter, recording,
  output, parameters, part), starts and stops it; any client reads `Status` and `Logs`. One job
  at a time (Stopped ⇄ Running, Error); every request is checked (known sorter, paths under the
  data root, a new output never overwritten, plain parameter names, none the server sets) and
  every control request audited (`audit.jsonl`, 0600). `dspk-stream::jobs` (`Jobs`,
  `JobRunner`); `dspk serve --data` runs `dspk-cli-sorter`.
- **Fetch** files and directories (a `.sorting.zarr`) under the data root (`Session::fetch`,
  never overwriting, names from the server checked).
- **`dspk remote <addr> --identity <file>`**: `info`, `files`, `sort … [--wait]`, `status
  [--follow]`, `logs`, `stop`, `fetch`. `dspk clients enroll --out -` writes to standard output.

### Added

- `deploy/`: dspk as a server in a Podman container (targets `cpu`, `nvidia`, `mesa`), hardened
  (non-root, read-only root, no capabilities), with a systemd Quadlet unit; tested with CUDA and
  Vulkan on an NVIDIA GPU.
- `dspk serve --name`: the host names clients use, on the self-signed certificate.
- `dspk doctor` says in one line why a runtime is not usable, and warns when the selected one
  has no device.

- **`dspk-app` on crates.io** (`cargo install dspk-app`), with its core `dspk-app-core` and the
  electrophysiology plugin `dspk-app-synapse`. Four workspaces on one timeline:
  - Explore: traces and heatmaps from min/max pyramids, epochs, a timeline of sources.
  - Pipeline: an infinite canvas of the session's graph (sources, ops by family and type,
    views, writes), layers, recipes (reusable groups of ops), a live device preview per op.
  - Sorting: runs the sorters through `dspk-cli-sorter`; units, templates (multi-select) and
    channels; the sorter on the left, its parameters on the right.
  - Curation: correlograms, ISI, templates, amplitudes, waveforms, features and the probe as
    zoomable charts with axes; merge, split (lasso), label, undo, save to `.sorting.zarr`.
- The session is one JSON document (`current-session.json`) changed only by commands, with undo
  and redo. Side panels are resizable and collapsible.
- dspk-pipeline: `PipelineSpec::branches`, several outputs from one read of the recording.

## 0.0.5 — 2026-11-05

### Changed (install)

- The sorter program `dspk-sorters` is now `dspk-cli-sorter`, in `plugins/cli/`: a plugin the
  command line (`dspk sort`) runs as a separate program (GPL-3.0, never linked). Release files
  `dspk-cli-sorter-<target>` and `dspk-cli-sorter-manifest.json`; environment variables
  `DSPK_CLI_SORTER_BIN` and `DSPK_CLI_SORTER_RELEASE_URL` (were `DSPK_SORTERS_*`).
  `dspk sorters install` installs it.

### Added

- Python: `dspk.ops.math.channel_mad` (median absolute deviation per channel, on the device).
- dspk-pipeline: `RunReport::timings` (`StageTimings`: read wait, device, write wait, encode,
  disk), in the CLI output, `dspk run --json` and the Python reports.
- dspk-io: `ZarrWriter`, a Zarr recording written from blocks of columns in order.
- dspk-ops: `core::buffer::{fill, copy}`, `core::layout::transpose_strided`.

### Changed

- **Synapse ready for publication, one crate per upstream lineage** (none of these names was on
  crates.io before):
  - `dspk-synapse-io` merged into `dspk-synapse` (`dspk_synapse::io`).
  - `dspk-synapse-hub` → `dspk-hub` (`hub/`): generic verified downloads with data catalogs per
    domain (feature `synapse`: Kilosort4's `wTEMP.npz`); `dspk_hub::pull(id)`. The
    `dspk-sorters` installer moved into the CLI. `dspk hub` lists the hub catalog.
  - `dspk-synapse-ml`: manifests only say how to run a model; downloads come from the hub
    catalog (no `ModelHub`; `DSPK_MODEL_CATALOG` overrides model manifests, `DSPK_HUB_CATALOG`
    downloads). The CLI no longer depends on it.
  - Sorters: `dspk-ks4` → `dspk-sorter-kilosort` (features `ks4`, `emusort`; templates through
    `dspk-hub`, no ML dependency; provenance text says upstream's code was read);
    `dspk-ms5` → `dspk-sorter-ms5` (with its own isosplit6); `dspk-sc2` + `dspk-tdc2` →
    `dspk-sorter-si` (features `sc2`, `tdc2`; SpikeInterface's isosplit and waveform cutting, no
    MS5 dependency). isosplit is duplicated into its two owners, so `dspk-synapse` is MIT OR
    Apache-2.0 with no Apache-only part.
  - `dspk` (umbrella): features `synapse`, `hub`.
- **Breaking (Rust):** dspk-ops has one error type, `OpsError` / `OpsResult` (was `FilterError`
  for filters and `dspk_core::DspResult` for stored-sample unpacking); `From<OpsError> for
  DspError` keeps `?` working in code returning `DspResult`.
- **Breaking (Rust):** every operation on device buffers is `execute_<op>`, data first:
  `execute_filter(client, input, output, channels, samples, sample_rate, spec)` (was the filter
  first), `resample_poly[_with]` → `execute_resample_poly[_with]`, `decimate` →
  `execute_decimate`. Parameter names of `execute_scaling` / `execute_clamp`: `len`, `scale`,
  `offset` / `min`, `max`.
- Vectorized kernels run on every row length: rows the vector width does not divide (385
  channels, 66 234-sample zero-phase windows) used to fall back to scalar code; FIR, running
  median, `resample_poly`, CAR and CMR now store their last vector lane by lane, and the IIR's
  time-major lanes are padded to the width. Still bit-identical to the scalar kernels. Autotune
  keys renamed, so cached choices are measured again once.
- `dspk run` / `dspk.pipeline.run`: a writer thread takes downloaded windows through a bounded
  queue, so writing overlaps reading and the device; Zarr output is written chunk by chunk as the
  run goes instead of converted from a temporary raw file at the end.
- **Parallel, compressed writing (default on):** Zarr chunks are compressed and stored on several
  threads, raw output frames built on several threads. New `write` node settings `compression`
  (`{"codec": "zstd", "level": 3}` default, `blosc_lz4`, `none`), `chunk_samples` (Zarr chunk
  length, default 5000, independent of the processing windows) and `parallel` (default `true`);
  the same in `dspk_io::ZarrOptions` and Python `dspk.io.write_zarr(..., compression="zstd",
  level=None, parallel=True)` (its `chunk_samples` default is now 5000, `ZARR_CHUNK_SAMPLES`).
  Output is float32 whatever the input's stored type. **Breaking (Rust):** `dspk_io::write_zarr`
  and `ZarrWriter::create` take `&ZarrOptions` instead of a chunk length.
- Dependencies: pyo3 / numpy 0.30, gpui-kit 0.9 (dspk-app), tonic 0.14.9, toml 1.2, maturin 1.16.

### Sorters (speed)

- MountainSort 5 on 2 s × 384 channels (CUDA): **117 s → 51 s**.
  - The per-channel classifiers are fitted on several threads (each with its own device stream;
    same arithmetic per channel; byte-identical output) and their PCA is exact through the
    snippets' Gram matrix (`TopComponentsOptions::dual_max_rows`, MS5
    `classifier_dual_max_rows = 1024`): classifiers 84 s → 14 s. Exact like upstream's, so
    results can differ from 0.0.4's randomized fit (one spike of 115 on the test excerpt).
  - The isosplit6 subdivision runs the two halves of each split on two threads (same labels).
  - `Mountainsort5Config::parallel` (default `true`) switches both off.
- dspk-ops: `TopComponentsOptions::dual_max_rows` (default 0, off): exact PCA of few rows
  through their Gram matrix.
- CLI (`dspk sort`, `dspk-sorters`): a recording with more channels than its probe has sites
  (SpikeGLX's sync channel) is read on the probe's channels, with a note, instead of refused.

### Project

- CI runs only the checks a change can affect; documentation alone runs none.
- `CITATION.cff`, issue forms, pull request template, `CONTRIBUTING.md`, `SECURITY.md`, this
  changelog.

## 0.0.4 — 2026-10-29

### Added

- `dspk-sorters`: every spike sorter (Kilosort4, EMUsort, MountainSort 5, SpyKING CIRCUS 2,
  Tridesclous 2) in one program, GPL-3.0 as a whole, attached to each GitHub release.
  `dspk sort …` runs it as a separate process; `dspk sorters install` downloads and verifies it
  (SHA-256 manifest); `dspk-sorters licenses` prints every licence.
- `dspk-pipeline` is published on crates.io.
- dspk-ops: `math::execute_channel_mad` (NumPy median and median absolute deviation per channel,
  on the device); `reduce::row_kth` (percentiles) and `row_abs_dev_kth`.
- `benchmarks/signal-operations/scipy_timing.py`: time and agreement against scipy / NumPy.
- An example pipeline spec, `playground/base/pipelines/neuropixels_preprocess.json`.

### Changed

- Vectorized kernels (`Vector<F, N>`), chosen per device by the autotuner and bit-identical to the
  scalar ones: FIR, `resample_poly`, running median, common median and common average reference,
  IIR pass. On CubeCL's CPU runtime 2–10× faster (e.g. FIR 175 → 33 ms, common median reference
  1561 → 239 ms on 384 × 60 000); several GPU kernels faster too.
- Common median reference by bitonic sort on GPUs (autotuned against rank counting).
- The `dspk` command line no longer links any sorter: it is MIT OR Apache-2.0.
- Synapse split into one crate per sorter, each with its licence and notice: `dspk-ks4`
  (GPL-3.0), `dspk-ms5` (Apache-2.0), `dspk-sc2`, `dspk-tdc2`; shared parts in `dspk-synapse`.
- SpyKING CIRCUS 2 and Tridesclous 2 compute their noise levels on the device.

### Fixed

- A process could abort at exit after its work ("thread local panicked on drop", upstream
  tracel-ai/cubecl#1981): only wgpu devices are shut down at exit now.
- The Python sdist carries its licence files (PyPI rejected the 0.0.3 sdist).
- Release workflow: a re-run finishes a partial crates.io publish; crates new to crates.io are
  skipped with a warning; PyPI receives only wheels and the sdist.

## 0.0.3 — 2026-10-28

Pipeline engine v2 and `dspk run`; the full set of Python operations; recordings uploaded in their
stored integer type and converted on the device; a faster CPU runtime (contiguous work per thread).

## 0.0.2 — 2026-10-28

Python bindings (`pip install dspk`), a fix to the dspk-ops CPU runtime, CI and tag-driven releases
with trusted publishing.

## 0.0.1 — 2026-10-28

First release of the crates on crates.io.
