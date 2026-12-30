//! A sorting's curation as a document of kitchen's runtime (its standard, §6.5): the desktop app, a
//! page, a script and an agent send the same edits to the same one, and each sees the others'.
//!
//! - An edit ([`CurationEdit`]) is a [`CurationOp`] without the new unit's id, which the document
//!   chooses and answers. Each is checked against what the edits before it left
//!   ([`UnitLedger::check`]), and records who made it, through what and when.
//! - Undo takes back everything one apply made, whoever made it. The file keeps no groups: the
//!   edits of a curation opened again are taken back one by one.
//! - A unit id is given once. One that was taken back is not given to another unit while the
//!   document is open.
//! - The file is `dspk-curation.json` in the sorting's folder, as [`Curation`] reads and writes
//!   it. It is not written over when something else changed it.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use dspk_ops::base::DspError;
use dspk_synapse::curation::{CURATION_FILE, Curation, CurationOp, EditMeta, SortingData, UnitLedger};
use kitchen_client::{Caller, DocKind, Document, Kind, Reply, RuntimeError};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::labels;
use super::open::{Curations, OpenCuration};

/// The kind's name in `doc.open`.
pub const KIND: &str = "curation";

/// One edit of a sorting's curation; units by their ids. A merge and a split make a unit: its id is
/// in the answer (`made`), not in the edit.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum CurationEdit {
    /// Labels `units`: `good`, `mua`, `noise`, `unsorted`, or a label of your own.
    Label { units: Vec<usize>, label: String },
    /// Makes `units` (two or more) one new unit, labelled unsorted. Makes `{"unit": id}`.
    Merge { units: Vec<usize> },
    /// Moves the spikes of `unit` at the sample times `spikes` to a new unit, labelled unsorted.
    /// Makes `{"unit": id}`.
    Split { unit: usize, spikes: Vec<u64> },
    /// Takes the merged unit `unit` apart: the units merged into it come back, and it is gone.
    /// Makes `{"units": [ids]}`.
    Unmerge { unit: usize },
}

impl CurationEdit {
    fn parse(edit: &Value) -> Result<Self, String> {
        if edit.get("into").is_some() {
            return Err("leave `into` out: the document chooses the new unit's id and answers it".into());
        }
        Self::deserialize(edit).map_err(|e| format!("not an edit of a curation: {e}"))
    }

    /// The edit as the log keeps it; a unit it makes has the id `into`.
    fn into_op(self, into: usize) -> CurationOp {
        match self {
            Self::Label { units, label } => CurationOp::Label { units, label: labels::label(&label).to_string() },
            Self::Merge { units } => CurationOp::Merge { units, into },
            Self::Split { unit, spikes } => CurationOp::Split { unit, spikes, into },
            Self::Unmerge { unit } => CurationOp::Unmerge { unit },
        }
    }
}

/// What the document holds. The units are in `curation.units`, a page at a time.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CurationBody {
    /// The edits made, in order.
    pub edits: Vec<MadeEdit>,
    /// How many edits are undone and can be put back.
    pub undone: usize,
    /// Units now.
    pub units: usize,
    /// Spikes of the sorting.
    pub spikes: usize,
    /// The labels in use, and how many units have each.
    pub labels: BTreeMap<String, usize>,
    /// The id the next merge or split gives its unit.
    pub next_id: usize,
}

/// An edit made: what, by whom, through what and when.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct MadeEdit {
    #[serde(flatten)]
    pub edit: Made,
    /// UTC, RFC 3339.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub at: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub by: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub via: Option<String>,
    /// Edits with the same number were made together: one undo takes them all back.
    pub group: usize,
}

/// A [`CurationOp`] without its spikes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum Made {
    Label {
        units: Vec<usize>,
        label: String,
    },
    Merge {
        units: Vec<usize>,
        into: usize,
    },
    /// `spikes`: how many sample times it names.
    Split {
        unit: usize,
        spikes: usize,
        into: usize,
    },
    Unmerge {
        unit: usize,
    },
}

impl From<&CurationOp> for Made {
    fn from(op: &CurationOp) -> Self {
        match op {
            CurationOp::Label { units, label } => Self::Label { units: units.clone(), label: label.clone() },
            CurationOp::Merge { units, into } => Self::Merge { units: units.clone(), into: *into },
            CurationOp::Split { unit, spikes, into } => Self::Split { unit: *unit, spikes: spikes.len(), into: *into },
            CurationOp::Unmerge { unit } => Self::Unmerge { unit: *unit },
        }
    }
}

/// The JSON Schema of `T`.
pub(super) fn schema_of<T: JsonSchema>() -> Value {
    serde_json::to_value(schemars::schema_for!(T)).unwrap_or(Value::Null)
}

/// `e` as the runtime tells it.
pub(super) fn failed(e: DspError) -> RuntimeError {
    match e {
        DspError::Io(message) => RuntimeError::Io(message),
        e => RuntimeError::Invalid(e.to_string()),
    }
}

/// The kind `curation`: opens the curation of a `.sorting.zarr`.
pub struct CurationKind {
    curations: Curations,
}

impl Curations {
    /// The kind of document whose open ones are these.
    pub fn kind(&self) -> CurationKind {
        CurationKind { curations: self.clone() }
    }
}

impl Kind for CurationKind {
    fn describe(&self) -> DocKind {
        DocKind {
            kind: KIND.into(),
            summary: "The curation of a sorting (.sorting.zarr): its units labelled, merged and split".into(),
            edit: schema_of::<CurationEdit>(),
            body: schema_of::<CurationBody>(),
        }
    }

    fn open(&self, path: &Path) -> Reply<Box<dyn Document>> {
        Ok(Box::new(CurationDocument::open(&self.curations, path)?))
    }
}

/// The open curation of one sorting.
pub struct CurationDocument {
    curations: Curations,
    open: Arc<OpenCuration>,
    log: Curation,
    /// The units after `log`'s edits.
    ledger: UnitLedger,
    /// Past every unit id given so far, also to units taken back since.
    next_id: usize,
    /// How many edits each apply made, in order: together all of `log.ops`.
    groups: Vec<usize>,
    /// As `groups`, of the applies undone, the last undone last: together all of `log.undone`.
    undone: Vec<usize>,
    /// The curation file as last read or written; `None`: there was none.
    file: Option<Vec<u8>>,
    /// The sorting's own description when it was read.
    manifest: Option<Vec<u8>>,
    /// The sorting is in memory ([`Curations::hand`]): nothing is on a disk.
    in_memory: bool,
}

/// The bytes of the file at `path`; `None` when there is none.
fn read_if_there(path: &Path) -> Reply<Option<Vec<u8>>> {
    match std::fs::read(path) {
        Ok(bytes) => Ok(Some(bytes)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(RuntimeError::Io(format!("{}: {e}", path.display()))),
    }
}

fn manifest_of(store: &Path) -> PathBuf {
    store.join("zarr.json")
}

/// Past every unit id `log` gave, also to the units it can still put back.
fn past_given(log: &Curation, ledger: &UnitLedger) -> usize {
    let given = log.undone.iter().filter_map(|(op, _)| match op {
        CurationOp::Merge { into, .. } | CurationOp::Split { into, .. } => Some(into.saturating_add(1)),
        _ => None,
    });
    given.fold(ledger.next_id(), usize::max)
}

impl CurationDocument {
    fn open(curations: &Curations, path: &Path) -> Reply<Self> {
        if let Some(handed) = curations.handed(path) {
            return Ok(Self::of(curations, path, handed.sorting, handed.log, None));
        }
        if !path.is_dir() {
            return Err(RuntimeError::NotFound(format!("{}: there is no sorting folder here", path.display())));
        }
        // Read before what is made of them: written meanwhile, a save says so
        let manifest = read_if_there(&manifest_of(path))?;
        let file = read_if_there(&path.join(CURATION_FILE))?;
        let base = Arc::new(labels::read(SortingData::load(path).map_err(failed)?));
        let log = Curation::load(path).map_err(failed)?;
        Ok(Self::of(curations, path, base, log, Some((file, manifest))))
    }

    /// `disk`: the curation file and the sorting's description as they were read; `None` for a
    /// sorting in memory.
    fn of(
        curations: &Curations,
        path: &Path,
        base: Arc<SortingData>,
        log: Curation,
        disk: Option<(Option<Vec<u8>>, Option<Vec<u8>>)>,
    ) -> Self {
        let in_memory = disk.is_none();
        let (file, manifest) = disk.unwrap_or_default();
        let ledger = UnitLedger::new(&base, &log.ops);
        Self {
            curations: curations.clone(),
            open: curations.add(path, base, &log),
            next_id: past_given(&log, &ledger),
            groups: vec![1; log.ops.len()],
            undone: vec![1; log.undone.len()],
            log,
            ledger,
            file,
            manifest,
            in_memory,
        }
    }

    /// The units and the curated sorting follow the log, after an undo or a redo.
    fn follow_log(&mut self) {
        self.ledger = UnitLedger::new(self.open.base(), &self.log.ops);
        self.open.set(&self.log);
    }

    /// Goes on from `log`, as saved: nobody's unsaved edits are left.
    fn go_back_to(&mut self, log: Curation) {
        self.groups = vec![1; log.ops.len()];
        self.undone = vec![1; log.undone.len()];
        self.log = log;
        self.follow_log();
        // Ids given to units thrown away are not given again
        self.next_id = self.next_id.max(past_given(&self.log, &self.ledger));
    }
}

impl Drop for CurationDocument {
    fn drop(&mut self) {
        self.curations.remove(&self.open);
    }
}

impl Document for CurationDocument {
    fn body(&self) -> Reply<Value> {
        let groups = self.groups.iter().enumerate().flat_map(|(g, &n)| std::iter::repeat_n(g + 1, n));
        let edits = self.log.ops.iter().zip(&self.log.meta).zip(groups).map(|((op, meta), group)| MadeEdit {
            edit: op.into(),
            at: meta.at.clone(),
            by: meta.by.clone(),
            via: meta.via.clone(),
            group,
        });
        let body = CurationBody {
            edits: edits.collect(),
            undone: self.log.undone.len(),
            units: self.ledger.alive().count(),
            spikes: self.open.base().times.len(),
            labels: self.ledger.labels(),
            next_id: self.next_id,
        };
        serde_json::to_value(body).map_err(|e| RuntimeError::Io(format!("the curation as JSON: {e}")))
    }

    fn apply(&mut self, caller: &Caller, edits: &[Value]) -> Reply<Vec<Value>> {
        if edits.is_empty() {
            return Ok(Vec::new());
        }
        // On copies: a refused edit leaves nothing of the ones before it
        let (mut ledger, mut next_id) = (self.ledger.clone(), self.next_id);
        let (mut ops, mut made) = (Vec::with_capacity(edits.len()), Vec::with_capacity(edits.len()));
        for (i, edit) in edits.iter().enumerate() {
            let refused = |why: String| {
                RuntimeError::Invalid(match edits.len() {
                    1 => why,
                    n => format!("edit {} of {n}: {why} (none of them was applied)", i + 1),
                })
            };
            let op = CurationEdit::parse(edit).map_err(refused)?.into_op(next_id);
            ledger.check(self.open.base(), &op).map_err(refused)?;
            made.push(match &op {
                CurationOp::Label { .. } => Value::Null,
                CurationOp::Merge { into, .. } | CurationOp::Split { into, .. } => {
                    next_id = into + 1;
                    json!({ "unit": into })
                }
                CurationOp::Unmerge { unit } => json!({ "units": ledger.parts(*unit).unwrap_or_default() }),
            });
            ledger.record(&op);
            ops.push(op);
        }
        let by = Some(caller.by.clone()).filter(|by| !by.is_empty());
        let meta = EditMeta { by, ..EditMeta::now(&caller.via) };
        self.groups.push(ops.len());
        self.undone.clear();
        for op in ops {
            self.log.push_with(op, meta.clone());
        }
        (self.ledger, self.next_id) = (ledger, next_id);
        self.open.set(&self.log);
        Ok(made)
    }

    fn undo(&mut self) -> bool {
        let Some(edits) = self.groups.pop() else { return false };
        for _ in 0..edits {
            self.log.undo();
        }
        self.undone.push(edits);
        self.follow_log();
        true
    }

    fn redo(&mut self) -> bool {
        let Some(edits) = self.undone.pop() else { return false };
        for _ in 0..edits {
            self.log.redo();
        }
        self.groups.push(edits);
        self.follow_log();
        true
    }

    fn history(&self) -> (bool, bool) {
        (!self.groups.is_empty(), !self.undone.is_empty())
    }

    fn unsaved(&self) -> bool {
        self.log.dirty()
    }

    fn save(&mut self) -> Reply<()> {
        let store = self.open.path();
        if self.in_memory {
            self.log.saved = self.log.ops.len();
            self.curations.keep(store, &self.log);
            return Ok(());
        }
        let path = store.join(CURATION_FILE);
        let io = |p: &Path, e: std::io::Error| RuntimeError::Io(format!("{}: {e}", p.display()));
        if read_if_there(&manifest_of(store))? != self.manifest {
            return Err(RuntimeError::Conflict(format!(
                "{} was written again since this curation was opened: its units may be others. Nothing was saved, \
                 and the edits are still here",
                store.display()
            )));
        }
        let text = serde_json::to_vec_pretty(&self.log.file())
            .map_err(|e| RuntimeError::Io(format!("{}: {e}", path.display())))?;
        let tmp = store.join(format!("{CURATION_FILE}.tmp"));
        std::fs::write(&tmp, &text).map_err(|e| io(&tmp, e))?;
        // Looked at last, right before it is replaced. A file that is gone holds nothing to lose
        let found = read_if_there(&path)?;
        if found.is_some() && found != self.file {
            let _ = std::fs::remove_file(&tmp);
            return Err(RuntimeError::Conflict(format!(
                "{} was changed by something else since it was read. Nothing was saved, and the edits are still \
                 here: move that file away and save again to keep them, or discard them to go on from that file",
                path.display()
            )));
        }
        std::fs::rename(&tmp, &path).map_err(|e| io(&path, e))?;
        self.file = Some(text);
        self.log.saved = self.log.ops.len();
        Ok(())
    }

    fn discard(&mut self) -> Reply<()> {
        let store = self.open.path().to_path_buf();
        if self.in_memory {
            let log = self.curations.handed(&store).map(|h| h.log).unwrap_or_default();
            self.go_back_to(log);
            return Ok(());
        }
        if read_if_there(&manifest_of(&store))? != self.manifest {
            // Another sorting in its place: read as one that is opened now
            *self = Self::open(&self.curations, &store)?;
            return Ok(());
        }
        // Read before what is made of it: written meanwhile, a save says so
        let file = read_if_there(&store.join(CURATION_FILE))?;
        let log = Curation::load(&store).map_err(failed)?;
        self.file = file;
        self.go_back_to(log);
        Ok(())
    }
}

#[cfg(test)]
mod tests;
