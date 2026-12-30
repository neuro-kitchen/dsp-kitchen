//! Curation served: what a server computes for the Curation of a page it serves (the page has no
//! files of its own; they are the server's). Calls by method, bodies and replies as JSON (but
//! `read`, raw bytes):
//!
//! - `files` [`FilesCall`] → [`SortingFiles`]: a `.sorting.zarr`'s files and their sizes;
//! - `read` [`ReadCall`] → bytes: a piece of one of them (a page reads the sorting in pieces, under
//!   its connection's message size, and computes the spike-train views itself);
//! - `units` [`UnitsCall`] → [`Units`]: the unit table as curated, sorted and filtered: what a client
//!   that draws its own list asks for (it needs no part of our app);
//! - `views` [`ViewsCall`] → [`Views`]: the views read from the recording (waveforms, features),
//!   computed here on the server's own recording rather than sending its windows to the page;
//! - `channel` [`ChannelCall`] → [`super::channel::ChannelUnits`]: a channel's units as the Sorting
//!   screen shows them, computed here as `views` are;
//! - `split` [`SplitCall`] → spike times (`Vec<u64>`): the lead unit's spikes inside a lasso,
//!   found here (a features lasso projects every spike of the unit, read from the recording as the
//!   views read it: one pass on the server, not a round trip per second of signal from the page);
//! - `save` [`SaveCall`]: the curation log written into the sorting, on the server.
//!
//! The page sends its curation edits with each `views` call, so units are numbered as on the page
//! (merges and splits add units), saved or not. Paths are under the server's data root, resolved
//! by the server (`resolve`); this module knows no transport.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, Weak};
use std::time::SystemTime;

use dspk_ops::base::{DspError, DspResult, RecordingSource};
use serde::{Deserialize, Serialize};

use super::channel::{ChannelCall, channel_units};
use super::table::UnitTable;
use super::views::{ViewsRequest, from_signal};
use dspk_synapse::curation::sorting::SortingData;
use dspk_synapse::curation::waveforms::Windows;
use dspk_synapse::curation::{CURATION_FILE, Curation, CurationOp, apply};

/// The plugin's id, as clients name it.
pub const PLUGIN: &str = "synapse";
/// The largest piece `read` gives (under a browser connection's 1 MiB messages).
pub const READ_MAX: u64 = 512 << 10;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FilesCall {
    /// The `.sorting.zarr`, under the data root.
    pub path: String,
}

/// A sorting's files: path inside the store, size in bytes.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct SortingFiles {
    pub files: Vec<(String, u64)>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReadCall {
    pub path: String,
    /// A file inside the store (as [`SortingFiles`] names it).
    pub file: String,
    pub offset: u64,
    pub len: u64,
}

/// The unit table's rows, in the order asked for.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UnitsCall {
    pub path: String,
    /// The client's curation edits, saved or not. `None`: the edits saved with the sorting.
    #[serde(default)]
    pub ops: Option<Vec<CurationOp>>,
    /// The column to sort by, as [`super::table`] names them.
    #[serde(default = "by_unit")]
    pub column: String,
    #[serde(default)]
    pub descending: bool,
    /// Only the units labelled so.
    #[serde(default)]
    pub label: Option<String>,
}

fn by_unit() -> String {
    "unit".into()
}

/// The answer to [`UnitsCall`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Units {
    /// Every label in the sorting (the filter's choices).
    pub labels: Vec<String>,
    /// Units in the sorting as curated, before the label filter.
    pub total: usize,
    pub units: Vec<UnitRow>,
    /// The edits the rows were computed with: the start of a client's own list.
    pub ops: Vec<CurationOp>,
    /// The first unit id free for a merge or a split.
    pub next_id: usize,
}

/// One unit. A metric the sorting does not have is `null` in JSON.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct UnitRow {
    pub unit: usize,
    pub label: String,
    pub spikes: usize,
    pub rate: Option<f64>,
    pub snr: Option<f64>,
    pub isi: Option<f64>,
    pub presence: Option<f64>,
    pub amp_cut: Option<f64>,
    pub score: Option<f64>,
}

/// A lasso to split the lead unit by: on the amplitude view (time s, amplitude) or on the
/// features view (PC1, PC2 of `basis`, which the page's views were computed with).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SplitCall {
    pub path: String,
    /// The page's curation edits, saved or not (units numbered as on the page).
    pub ops: Vec<CurationOp>,
    /// The unit split (its index after `ops`).
    pub unit: usize,
    pub polygon: Vec<(f32, f32)>,
    /// The features view's projection; `None`: an amplitude lasso.
    #[serde(default)]
    pub features: Option<super::views::FeatureBasis>,
    /// As [`ViewsCall::processing`]: the signal read as the views read it.
    #[serde(default)]
    pub processing: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ViewsCall {
    pub path: String,
    /// The page's curation edits, saved or not.
    pub ops: Vec<CurationOp>,
    pub request: ViewsRequest,
    /// The page's view processing (pipeline nodes in JSON, in order): waveforms and features
    /// from the signal as the page shows it. Applied by the server before the call reaches the
    /// service (which reads whatever recording it is given); empty: as stored.
    #[serde(default)]
    pub processing: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SaveCall {
    pub path: String,
    pub ops: Vec<CurationOp>,
    /// When and where each edit was made (one per edit); the server adds who (the client's name).
    #[serde(default)]
    pub meta: Vec<dspk_synapse::curation::EditMeta>,
    /// Edits undone and not replaced, as [`Curation::undone`] (the last undone last).
    #[serde(default)]
    pub undone: Vec<(CurationOp, dspk_synapse::curation::EditMeta)>,
}

/// Who calls: the client's name as the server knows it, and whether it may write (paired with
/// control); saving is refused to a client that may only read.
#[derive(Debug, Clone, Copy)]
pub struct Caller<'a> {
    pub name: &'a str,
    pub may_write: bool,
}

/// The server's side: sortings read once (again when their files change), and the open
/// recording's windows read once.
#[derive(Default)]
pub struct Service {
    sortings: Mutex<HashMap<PathBuf, (StoreStamp, Arc<SortingData>)>>,
    windows: Mutex<Option<CachedWindows>>,
}

/// The windows of the last recording asked about. The recording is held weakly: its address is not
/// given to another one meanwhile, and its files are not kept open.
struct CachedWindows {
    recording: Weak<dyn RecordingSource>,
    span: Option<std::ops::Range<u64>>,
    windows: Arc<Windows>,
}

/// The state of a store's files: how many, their bytes, and the last time one was written. The
/// curation log is not counted: a save does not change the sorting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct StoreStamp {
    files: usize,
    bytes: u64,
    modified: Option<SystemTime>,
}

impl StoreStamp {
    fn of(dir: &Path) -> DspResult<Self> {
        let mut stamp = Self { files: 0, bytes: 0, modified: None };
        for_each_file(dir, |path, meta| {
            if path.file_name().is_some_and(|n| n.to_string_lossy().starts_with(CURATION_FILE)) {
                return;
            }
            stamp.files += 1;
            stamp.bytes += meta.map_or(0, |m| m.len());
            stamp.modified = stamp.modified.max(meta.and_then(|m| m.modified().ok()));
        })?;
        Ok(stamp)
    }
}

fn bad(e: impl std::fmt::Display) -> DspError {
    DspError::InvalidConfig(format!("curation call: {e}"))
}

impl Service {
    /// Answers `method` with `body`; `resolve` checks a path under the data root, `recording` is
    /// the one the client has open (as stored).
    pub fn call(
        &self,
        method: &str,
        body: &[u8],
        resolve: &dyn Fn(&str) -> DspResult<PathBuf>,
        recording: Option<&Arc<dyn RecordingSource>>,
        caller: Caller,
    ) -> DspResult<Vec<u8>> {
        let json = |v: &dyn erased::Json| v.to_json();
        match method {
            "files" => {
                let call: FilesCall = serde_json::from_slice(body).map_err(bad)?;
                json(&files_of(&resolve(&call.path)?)?)
            }
            "read" => {
                let call: ReadCall = serde_json::from_slice(body).map_err(bad)?;
                read_piece(&resolve(&call.path)?, &call.file, call.offset, call.len)
            }
            "units" => {
                let call: UnitsCall = serde_json::from_slice(body).map_err(bad)?;
                let path = resolve(&call.path)?;
                let ops = match call.ops {
                    Some(ops) => ops,
                    None => Curation::load(&path)?.ops,
                };
                let sorting = apply(self.sorting(&path)?.as_ref(), &ops);
                json(&units_of(&sorting, ops, &call.column, call.descending, call.label.as_deref())?)
            }
            "views" => {
                let call: ViewsCall = serde_json::from_slice(body).map_err(bad)?;
                let path = resolve(&call.path)?;
                let recording = recording.ok_or_else(|| bad("no recording is open on the server"))?;
                let sorting = apply(self.sorting(&path)?.as_ref(), &call.ops);
                let windows = self.windows(recording, sorting.span());
                json(&from_signal(&sorting, &windows, &call.request, || false))
            }
            "channel" => {
                let call: ChannelCall = serde_json::from_slice(body).map_err(bad)?;
                let path = resolve(&call.path)?;
                let recording = recording.ok_or_else(|| bad("no recording is open on the server"))?;
                let sorting = apply(self.sorting(&path)?.as_ref(), &call.ops);
                let windows = self.windows(recording, sorting.span());
                json(&channel_units(&sorting, &windows, &call.request))
            }
            "split" => {
                let call: SplitCall = serde_json::from_slice(body).map_err(bad)?;
                let path = resolve(&call.path)?;
                let sorting = apply(self.sorting(&path)?.as_ref(), &call.ops);
                if call.unit >= sorting.units.len() {
                    return Err(bad(format!("no unit {} in the sorting as curated", call.unit)));
                }
                let spikes = match &call.features {
                    None => {
                        if sorting.amplitudes.is_empty() {
                            return Err(bad("this sorting stores no spike amplitudes: split it on Features"));
                        }
                        dspk_synapse::curation::split::spikes_in_polygon(&sorting, call.unit, &call.polygon)
                    }
                    Some(f) => {
                        let recording = recording.ok_or_else(|| bad("no recording is open on the server"))?;
                        let total = recording.info().samples;
                        dspk_synapse::curation::split::spikes_in_feature_polygon(
                            &sorting,
                            call.unit,
                            f.before,
                            f.after,
                            &f.basis,
                            &call.polygon,
                            total,
                            |range, out| recording.read(&[f.channel], range, out),
                        )?
                    }
                };
                json(&spikes)
            }
            "save" => {
                if !caller.may_write {
                    return Err(bad(format!(
                        "{} may only read (paired without --control): the curation is not saved on the server",
                        caller.name
                    )));
                }
                let call: SaveCall = serde_json::from_slice(body).map_err(bad)?;
                let path = resolve(&call.path)?;
                // Who made each edit: the client that sends them, unless the edit says
                let by = |mut m: dspk_synapse::curation::EditMeta| {
                    m.by.get_or_insert_with(|| caller.name.to_string());
                    m
                };
                let mut meta: Vec<_> = call.meta.into_iter().map(by).collect();
                meta.resize(call.ops.len(), by(dspk_synapse::curation::EditMeta::default()));
                let undone = call.undone.into_iter().map(|(op, m)| (op, by(m))).collect();
                let mut log = Curation { ops: call.ops, meta, undone, saved: 0 };
                log.save(&path)?;
                Ok(Vec::new())
            }
            other => Err(bad(format!("no method {other:?}"))),
        }
    }

    /// The sorting at `path`, read once and again when its files have changed.
    fn sorting(&self, path: &Path) -> DspResult<Arc<SortingData>> {
        // Before reading: a sorting written meanwhile is read again at the next call
        let stamp = StoreStamp::of(path)?;
        if let Some((at, s)) = self.sortings.lock().unwrap_or_else(|e| e.into_inner()).get(path) {
            if *at == stamp {
                return Ok(s.clone());
            }
        }
        let s = Arc::new(super::labels::read(SortingData::load(path)?));
        self.sortings.lock().unwrap_or_else(|e| e.into_inner()).insert(path.to_path_buf(), (stamp, s.clone()));
        Ok(s)
    }

    /// The windows of `recording` over `span` (the sorting's), read once (until another recording
    /// or sorting is asked about).
    pub(super) fn windows(
        &self,
        recording: &Arc<dyn RecordingSource>,
        span: Option<std::ops::Range<u64>>,
    ) -> Arc<Windows> {
        let mut cache = self.windows.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(c) = cache.as_ref() {
            if std::ptr::addr_eq(c.recording.as_ptr(), Arc::as_ptr(recording)) && c.span == span {
                return c.windows.clone();
            }
        }
        let windows = Arc::new(Windows::read_with(recording.info(), span.clone(), |channels, samples, out| {
            recording.read(channels, samples, out)
        }));
        *cache = Some(CachedWindows { recording: Arc::downgrade(recording), span, windows: windows.clone() });
        windows
    }
}

/// The rows of `sorting`, which `ops` were applied to.
pub(super) fn units_of(
    sorting: &SortingData,
    ops: Vec<CurationOp>,
    column: &str,
    descending: bool,
    label: Option<&str>,
) -> DspResult<Units> {
    let table = UnitTable::new(sorting).map_err(bad)?;
    let order = table.order(column, descending, label).map_err(bad)?;
    let known = |v: f64| v.is_finite().then_some(v);
    let units = order
        .into_iter()
        .map(|i| {
            let x = &sorting.units[i].info;
            UnitRow {
                unit: x.unit_id,
                label: x.quality_label.clone(),
                spikes: x.num_spikes,
                rate: known(x.firing_rate_hz),
                snr: known(x.snr as f64),
                isi: known(x.isi_violation_ratio),
                presence: known(x.presence_ratio),
                amp_cut: known(x.amplitude_cutoff),
                score: known(x.composite_score),
            }
        })
        .collect();
    // Merged units keep their ids: free is past every unit, alive or not
    let next_id = sorting.units.iter().map(|u| u.info.unit_id + 1).max().unwrap_or(0);
    Ok(Units { labels: table.labels, total: sorting.alive().count(), units, ops, next_id })
}

/// Calls `f` with every file under `dir` and its metadata (`None`: unreadable).
fn for_each_file(dir: &Path, mut f: impl FnMut(&Path, Option<&std::fs::Metadata>)) -> DspResult<()> {
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        for entry in std::fs::read_dir(&d).map_err(|e| DspError::Io(format!("{}: {e}", d.display())))? {
            let entry = entry.map_err(|e| DspError::Io(e.to_string()))?;
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else {
                f(&path, entry.metadata().ok().as_ref());
            }
        }
    }
    Ok(())
}

/// Every file of the store at `dir`, by its path inside it (with `/`), and its size.
pub fn files_of(dir: &Path) -> DspResult<SortingFiles> {
    let mut files = Vec::new();
    for_each_file(dir, |path, meta| {
        if let Ok(rel) = path.strip_prefix(dir) {
            let key = rel.components().map(|c| c.as_os_str().to_string_lossy()).collect::<Vec<_>>().join("/");
            files.push((key, meta.map_or(0, |m| m.len())));
        }
    })?;
    files.sort();
    Ok(SortingFiles { files })
}

/// `len` bytes (at most [`READ_MAX`]) of `file` inside the store `dir`, from `offset`.
pub fn read_piece(dir: &Path, file: &str, offset: u64, len: u64) -> DspResult<Vec<u8>> {
    use std::io::{Read as _, Seek as _, SeekFrom};
    // Inside the store only
    if file.split('/').any(|part| part == ".." || part.is_empty()) {
        return Err(bad(format!("{file:?} is not a file of the store")));
    }
    let path = dir.join(file);
    let mut f = std::fs::File::open(&path).map_err(|e| DspError::Io(format!("{}: {e}", path.display())))?;
    f.seek(SeekFrom::Start(offset)).map_err(|e| DspError::Io(e.to_string()))?;
    let mut out = Vec::new();
    f.take(len.min(READ_MAX)).read_to_end(&mut out).map_err(|e| DspError::Io(e.to_string()))?;
    Ok(out)
}

mod erased {
    /// A reply as JSON (one helper for every reply type).
    pub trait Json {
        fn to_json(&self) -> dspk_ops::base::DspResult<Vec<u8>>;
    }

    impl<T: serde::Serialize> Json for T {
        fn to_json(&self) -> dspk_ops::base::DspResult<Vec<u8>> {
            serde_json::to_vec(self).map_err(|e| dspk_ops::base::DspError::Io(format!("curation reply: {e}")))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dspk_ops::base::recording::synthetic::{SyntheticParams, SyntheticRecording};
    use dspk_synapse::io::sorting::save_sorting_zarr;
    use dspk_synapse::types::{SortedUnit, SortingOutput};

    /// A sorting's files are listed, and read back in pieces as they are on disk; a path out of
    /// the store is refused.
    #[test]
    fn a_stores_files_list_and_read_in_pieces() {
        let dir = std::env::temp_dir().join(format!("dspk_curation_service_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("spikes/times/c")).unwrap();
        std::fs::write(dir.join("zarr.json"), "{}").unwrap();
        let big: Vec<u8> = (0..(READ_MAX as usize + 100)).map(|i| (i % 251) as u8).collect();
        std::fs::write(dir.join("spikes/times/c/0"), &big).unwrap();
        let files = files_of(&dir).unwrap();
        assert_eq!(files.files, vec![("spikes/times/c/0".to_string(), big.len() as u64), ("zarr.json".to_string(), 2)]);
        let first = read_piece(&dir, "spikes/times/c/0", 0, u64::MAX).unwrap();
        assert_eq!(first.len() as u64, READ_MAX, "at most READ_MAX at a time");
        let rest = read_piece(&dir, "spikes/times/c/0", READ_MAX, u64::MAX).unwrap();
        assert_eq!([first, rest].concat(), big);
        assert!(read_piece(&dir, "../outside", 0, 10).is_err());
        let service = Service::default();
        let resolve = |p: &str| -> DspResult<PathBuf> { Ok(dir.join(p)) };
        let listed: SortingFiles = serde_json::from_slice(
            &service
                .call("files", br#"{"path": ""}"#, &resolve, None, Caller { name: "test", may_write: true })
                .unwrap(),
        )
        .unwrap();
        assert_eq!(listed.files.len(), 2);
        assert!(
            service
                .call(
                    "views",
                    br#"{"path": "", "ops": [], "request": {}}"#,
                    &resolve,
                    None,
                    Caller { name: "test", may_write: true }
                )
                .is_err(),
            "a malformed call is refused"
        );
        assert!(service.call("nothing", b"{}", &resolve, None, Caller { name: "test", may_write: true }).is_err());
        // Saving: refused to a client that may only read; else each edit says who sent it
        let save = br#"{"path": "", "ops": [{"op": "label", "units": [1], "label": "good"}], "meta": [{"at": "2026-11-17T10:00:00Z", "via": "page"}]}"#;
        let refused =
            service.call("save", save, &resolve, None, Caller { name: "alice", may_write: false }).unwrap_err();
        assert!(refused.to_string().contains("alice may only read"), "{refused}");
        service.call("save", save, &resolve, None, Caller { name: "lab", may_write: true }).unwrap();
        let saved = dspk_synapse::curation::Curation::load(&dir).unwrap();
        assert_eq!((saved.meta[0].by.as_deref(), saved.meta[0].via.as_deref()), (Some("lab"), Some("page")));
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn write(dir: &Path, times: Vec<u64>) {
        let n = times.len();
        let unit = SortedUnit::from_spikes(0, 0, times, vec![50.0; n], vec![[0.0; 3]; n], None, 30_000.0, 30_000, 1.0);
        save_sorting_zarr(&SortingOutput::new("test", 30_000.0, 30_000, None, vec![unit], None), dir).unwrap();
    }

    /// A sorting written again at the same path is read again; one that did not change, or whose
    /// curation was saved, is not.
    #[test]
    fn a_rewritten_sorting_is_read_again() {
        let dir = std::env::temp_dir().join(format!("dspk_curation_service_{}.sorting.zarr", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let service = Service::default();
        write(&dir, vec![100, 900]);
        let first = service.sorting(&dir).unwrap();
        assert_eq!(first.times.len(), 2);
        Curation::default().save(&dir).unwrap();
        assert!(Arc::ptr_eq(&first, &service.sorting(&dir).unwrap()), "read once");
        std::fs::remove_dir_all(&dir).unwrap();
        write(&dir, vec![100, 900, 1500, 2100]);
        assert_eq!(service.sorting(&dir).unwrap().times.len(), 4, "the new sorting");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// `units` answers the table as curated: the edits sent, or else the saved ones; filtered,
    /// sorted, and with the id a merge may take. A merged unit's numbers are its own.
    #[test]
    fn units_follow_the_edits() {
        let dir = std::env::temp_dir().join(format!("dspk_curation_units_{}.sorting.zarr", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let unit = |id: usize, times: Vec<u64>| {
            let n = times.len();
            SortedUnit::from_spikes(id, 0, times, vec![50.0; n], vec![[0.0; 3]; n], None, 30_000.0, 30_000, 1.0)
        };
        let units = vec![unit(0, vec![100, 900]), unit(1, vec![200, 5_000, 9_000]), unit(2, vec![400])];
        save_sorting_zarr(&SortingOutput::new("test", 30_000.0, 30_000, None, units, None), &dir).unwrap();
        let service = Service::default();
        let ask = |body: &str| -> Units {
            let resolve = |_: &str| -> DspResult<PathBuf> { Ok(dir.clone()) };
            let caller = Caller { name: "test", may_write: false };
            serde_json::from_slice(&service.call("units", body.as_bytes(), &resolve, None, caller).unwrap()).unwrap()
        };
        let ids = |u: &Units| u.units.iter().map(|r| r.unit).collect::<Vec<_>>();
        let all = ask(r#"{"path": "", "column": "spikes", "descending": true}"#);
        assert_eq!((ids(&all), all.total, all.next_id), (vec![1, 0, 2], 3, 3));

        let edits = r#"[{"op": "merge", "units": [0, 1], "into": 3}, {"op": "label", "units": [3], "label": "good"}]"#;
        let merged = ask(&format!(r#"{{"path": "", "ops": {edits}}}"#));
        assert_eq!((ids(&merged), merged.next_id), (vec![2, 3], 4));
        assert_eq!(merged.units[1].spikes, 5);
        // One second of recording: the rate is that of the merged spikes; SNR and score are unknown
        assert_eq!((merged.units[1].rate, merged.units[1].snr, merged.units[1].score), (Some(5.0), None, None));
        assert_eq!((merged.units[0].rate, merged.units[0].snr), (all.units[2].rate, all.units[2].snr));
        assert!(merged.units[0].snr.is_some(), "a unit not merged keeps its SNR");
        let good = ask(&format!(r#"{{"path": "", "ops": {edits}, "label": "good"}}"#));
        assert_eq!((ids(&good), good.total), (vec![3], 2));

        let mut log = Curation::default();
        log.push(CurationOp::Label { units: vec![2], label: "mua".into() });
        log.save(&dir).unwrap();
        assert_eq!(ask(r#"{"path": "", "label": "mua"}"#).ops, log.ops, "the saved edits");
        assert_eq!(ids(&ask(r#"{"path": "", "ops": [], "label": "mua"}"#)), Vec::<usize>::new(), "none sent");
        // The sorter's own label, as curation names it
        assert_eq!(ids(&ask(r#"{"path": "", "ops": [], "label": "noise"}"#)), [0, 2]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Windows are kept for the recording they were read from, never given for another one, also
    /// when the first was closed.
    #[test]
    fn windows_belong_to_one_recording() {
        let recording = || -> Arc<dyn RecordingSource> {
            let params = SyntheticParams { channels: 2, duration_sec: 0.5, ..Default::default() };
            Arc::new(SyntheticRecording::new(params).unwrap())
        };
        let service = Service::default();
        let a = recording();
        let of_a = service.windows(&a, None);
        assert!(Arc::ptr_eq(&of_a, &service.windows(&a, None)), "read once");
        drop(a);
        assert!(!Arc::ptr_eq(&of_a, &service.windows(&recording(), None)), "another recording");
    }
}
