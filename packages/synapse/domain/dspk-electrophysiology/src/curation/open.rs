//! The curations open now, shared by their documents ([`super::document`]), the calls that read
//! them ([`super::methods`]) and the program that draws them.
//!
//! A program makes one [`Curations`], gives its kind to kitchen's runtime, and answers the calls
//! it lists with it:
//!
//! ```ignore
//! let curations = Curations::default();
//! // The kind, for the runtime's documents (`doc.open` with kind "curation", `doc.apply`, …)
//! let documents = kitchen_client::Documents::new([Arc::new(curations.kind()) as Arc<dyn Kind>]);
//! // The app's own calls: listed (`methods`) and answered (`app.call`)
//! let methods = curations.methods();
//! let answer = curations.call("curation.units", json!({"path": "a.sorting.zarr"}), &host)?;
//! // In the same program, the sorting to draw, with no JSON
//! let sorting = curations.get(&path).map(|open| open.now().sorting());
//! ```
//!
//! `host` ([`super::methods::Host`]) says where a path is, which file a document's id stands for,
//! and which recording the views read.
//!
//! The curated sorting is computed by the first who asks for it after a change, once, and shared.
//! Nobody else waits for that: not an edit, not a reader of the document's body, not another
//! sorting's reader.
//!
//! Two kinds of program have no sorting on a disk of theirs. A page that picked a folder has it in
//! memory: it hands it over ([`Curations::hand`]), and its document is opened from that. A page that
//! a server serves has the document there: it follows it ([`Curations::follow`]), so that what draws
//! finds the curated sorting in the same place on every target.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

use dspk_synapse::curation::{Curation, CurationOp, SortingData, apply};

use super::service::Service;

/// The open curations (see the module). Clones share them.
#[derive(Clone, Default)]
pub struct Curations {
    open: Arc<Mutex<HashMap<PathBuf, Vec<Arc<OpenCuration>>>>>,
    /// The sortings in memory, by the path they are opened with.
    handed: Arc<Mutex<HashMap<PathBuf, Handed>>>,
    /// The recording's windows the views read, kept as the service keeps them.
    pub(super) service: Arc<Service>,
}

/// A sorting in memory, and its log as last saved.
#[derive(Clone)]
pub(super) struct Handed {
    pub(super) sorting: Arc<SortingData>,
    pub(super) log: Curation,
}

/// A curation whose document is somewhere else, as this program last heard of it. Dropped, it is no
/// longer open here.
pub struct Following {
    curations: Curations,
    open: Arc<OpenCuration>,
}

impl Following {
    /// The log is now `log`.
    pub fn set(&self, log: &Curation) {
        self.open.set(log);
    }
}

impl Drop for Following {
    fn drop(&mut self) {
        self.curations.remove(&self.open);
    }
}

/// An open curation: the sorting as the sorter left it, and as curated now.
pub struct OpenCuration {
    path: PathBuf,
    base: Arc<SortingData>,
    now: Mutex<Curated>,
}

/// A sorting as curated at one moment: later edits do not change it.
#[derive(Clone)]
pub struct Curated {
    base: Arc<SortingData>,
    log: Arc<Curation>,
    change: u64,
    sorting: Arc<OnceLock<Arc<SortingData>>>,
}

pub(super) fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

/// One spelling per file: links followed, where there is a file.
fn key(path: &Path) -> PathBuf {
    std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
}

impl Curations {
    /// The open curation of the sorting at `path`; `None` when no document has it open.
    pub fn get(&self, path: &Path) -> Option<Arc<OpenCuration>> {
        lock(&self.open).get(&key(path))?.last().cloned()
    }

    /// The sortings whose curation is open.
    pub fn paths(&self) -> Vec<PathBuf> {
        let mut paths: Vec<PathBuf> = lock(&self.open).values().flatten().map(|o| o.path.clone()).collect();
        paths.sort();
        paths.dedup();
        paths
    }

    /// Hands over a sorting that is in memory: `doc.open` of `path` opens it, with the edits of
    /// `log`. A save keeps the log here, and [`Curated::log`] gives it for a file.
    pub fn hand(&self, path: &Path, sorting: Arc<SortingData>, log: Curation) {
        lock(&self.handed).insert(key(path), Handed { sorting, log });
    }

    pub(super) fn handed(&self, path: &Path) -> Option<Handed> {
        lock(&self.handed).get(&key(path)).cloned()
    }

    /// The log of the sorting handed over at `path` is saved: a discard goes back to it.
    pub(super) fn keep(&self, path: &Path, log: &Curation) {
        if let Some(handed) = lock(&self.handed).get_mut(&key(path)) {
            handed.log = log.clone();
        }
    }

    /// Shows the curation of `path`, whose document another program has, with its log as it is
    /// there now.
    pub fn follow(&self, path: &Path, base: Arc<SortingData>, log: &Curation) -> Following {
        Following { curations: self.clone(), open: self.add(path, base, log) }
    }

    pub(super) fn add(&self, path: &Path, base: Arc<SortingData>, log: &Curation) -> Arc<OpenCuration> {
        let now = Mutex::new(Curated::new(base.clone(), log, 0));
        let opened = Arc::new(OpenCuration { path: path.to_path_buf(), base, now });
        lock(&self.open).entry(key(path)).or_default().push(opened.clone());
        opened
    }

    pub(super) fn remove(&self, closed: &Arc<OpenCuration>) {
        // By the curation, not by its path: the file may be gone, and its spelling with it
        lock(&self.open).retain(|_, of_path| {
            of_path.retain(|o| !Arc::ptr_eq(o, closed));
            !of_path.is_empty()
        });
    }
}

impl OpenCuration {
    /// The sorting's folder, as it was opened.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// The sorting as the sorter left it.
    pub fn base(&self) -> &Arc<SortingData> {
        &self.base
    }

    /// The sorting as curated now. Never waits for anything but another caller of this.
    pub fn now(&self) -> Curated {
        lock(&self.now).clone()
    }

    /// The log is now `log`.
    pub(super) fn set(&self, log: &Curation) {
        let mut now = lock(&self.now);
        *now = Curated::new(self.base.clone(), log, now.change + 1);
    }
}

impl Curated {
    fn new(base: Arc<SortingData>, log: &Curation, change: u64) -> Self {
        let sorting = if log.ops.is_empty() { OnceLock::from(base.clone()) } else { OnceLock::new() };
        Self { base, log: Arc::new(log.clone()), change, sorting: Arc::new(sorting) }
    }

    /// The sorting with the edits applied. Computed on the first call after a change (off a UI
    /// thread: a large sorting takes a while), the same for every caller.
    pub fn sorting(&self) -> Arc<SortingData> {
        self.sorting.get_or_init(|| Arc::new(apply(&self.base, &self.log.ops))).clone()
    }

    /// [`Self::sorting`] when somebody computed it already.
    pub fn ready(&self) -> Option<Arc<SortingData>> {
        self.sorting.get().cloned()
    }

    /// The edits applied, in order.
    pub fn edits(&self) -> &[CurationOp] {
        &self.log.ops
    }

    /// The whole log: the edits with who made them and when, and those undone.
    pub fn log(&self) -> &Curation {
        &self.log
    }

    /// One more with every change since the document was opened: what a program compares to know
    /// whether to draw again.
    pub fn change(&self) -> u64 {
        self.change
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dspk_synapse::curation::sorting::testing::sorting_of_units;

    fn labelled(units: &[usize]) -> Curation {
        let mut log = Curation::default();
        for &unit in units {
            log.push(CurationOp::Label { units: vec![unit], label: "good".into() });
        }
        log
    }

    #[test]
    fn the_curated_sorting_is_computed_once_per_change() {
        let base = Arc::new(sorting_of_units(&[(5, 0, 3), (6, 0, 2)]));
        let curations = Curations::default();
        let path = Path::new("/nowhere/a.sorting.zarr");
        let open = curations.add(path, base.clone(), &labelled(&[]));
        assert!(Arc::ptr_eq(&open.now().sorting(), &base), "no edits: the sorting itself");

        open.set(&labelled(&[5]));
        let before = open.now();
        assert!(before.ready().is_none(), "nobody asked yet");
        let sorting = before.sorting();
        assert!(Arc::ptr_eq(&sorting, &open.now().sorting()), "once, for everybody");
        assert_eq!(sorting.units[0].info.quality_label, "good");

        open.set(&labelled(&[5, 6]));
        assert!(Arc::ptr_eq(&before.sorting(), &sorting), "a moment stays as it was");
        assert_eq!((before.change(), open.now().change(), open.now().edits().len()), (1, 2, 2));
        assert_eq!(open.now().sorting().units[1].info.quality_label, "good");
    }

    /// Two documents of one path (two opened at once, one of them let go): the one that stays is
    /// found.
    #[test]
    fn a_curation_is_found_while_it_is_open() {
        let base = Arc::new(sorting_of_units(&[(5, 0, 3)]));
        let (curations, path) = (Curations::default(), Path::new("/nowhere/b.sorting.zarr"));
        let first = curations.add(path, base.clone(), &labelled(&[]));
        let second = curations.clone().add(path, base, &labelled(&[]));
        assert!(Arc::ptr_eq(&curations.get(path).unwrap(), &second));
        curations.remove(&second);
        assert!(Arc::ptr_eq(&curations.get(path).unwrap(), &first));
        assert_eq!(curations.paths(), [path]);
        curations.remove(&first);
        assert!(curations.get(path).is_none() && curations.paths().is_empty());
    }

    /// What a page does with a document on its server: the log as it hears of it, drawn from here.
    #[test]
    fn a_curation_elsewhere_is_followed() {
        let base = Arc::new(sorting_of_units(&[(5, 0, 3), (6, 0, 2)]));
        let (curations, path) = (Curations::default(), Path::new("rec/c.sorting.zarr"));
        let following = curations.follow(path, base, &labelled(&[]));
        let open = curations.get(path).unwrap();
        following.set(&labelled(&[6]));
        assert_eq!(open.now().sorting().units[1].info.quality_label, "good");
        assert_eq!((open.now().log().ops.len(), open.now().change()), (1, 1));
        drop(following);
        assert!(curations.get(path).is_none());
    }
}
