//! A recording's epochs, saved after every change of them and read when the recording opens.
//!
//! Where ([`Home`]): in a recording dspk converted to NWB Zarr, NWB's own `/intervals/epochs`
//! table (seconds of the session; columns `label`, `kind`, `notes`, `dspk_id`), so the file other
//! NWB tools open has them; anywhere else (the original is never written), the `epochs` group of
//! `<recording>.dspk.zarr` ([`super`]): arrays `start_s` and `end_s` (seconds from the recording's
//! start, `float64`); ids, names, types and notes as attributes in the same order (`dspk_epochs`:
//! format version).

use std::path::{Path, PathBuf};

use dspk::io::container::zarr::{
    has_array, open_rw_store, read_array, read_node_attributes, write_array_f64, write_group,
};
use dspk::io::form::Form;
use dspk_ops::base::{DspError, DspResult};
use neuro_io::nwb::{IntervalTable, read_interval_table, write_intervals};
use serde_json::{Map, Value, json};

pub use crate::derived_names::Home;
use crate::epoch::EpochDoc;

/// The NWB table dspk's epochs are written to, and the column that marks them as dspk's.
const NWB_TABLE: &str = "epochs";
const NWB_ID: &str = "dspk_id";

/// Whether the NWB Zarr `nwb` has an `/intervals/epochs` table dspk wrote (the synapse plugin
/// reads every other table as the file's own epochs).
pub fn nwb_epochs_are_dspks(nwb: &Path) -> bool {
    read_node_attributes(nwb, &format!("/intervals/{NWB_TABLE}"))
        .and_then(|a| a.get("colnames").cloned())
        .and_then(|c| c.as_array().cloned())
        .is_some_and(|c| c.iter().any(|v| v.as_str() == Some(NWB_ID)))
}

/// Format version written in the root attributes.
pub const EPOCHS_VERSION: u32 = 1;
const EPOCHS_FORM: Form = Form { what: "epochs", field: "dspk_epochs", version: EPOCHS_VERSION, steps: &[] };

/// Saves `recording`'s epochs (all of them) in `home`, replacing what is there. Returns the store
/// written.
pub fn save(recording: &Path, epochs: &[EpochDoc], home: Home) -> DspResult<PathBuf> {
    match home {
        Home::Derived => save_derived(recording, epochs),
        Home::Nwb { start_sec } => save_nwb(recording, epochs, start_sec),
    }
}

/// `epochs` as `recording`'s `/intervals/epochs` (seconds of the session).
fn save_nwb(recording: &Path, epochs: &[EpochDoc], start_sec: f64) -> DspResult<PathBuf> {
    let col = |name: &str, f: fn(&EpochDoc) -> String| (name.to_string(), epochs.iter().map(f).collect());
    let table = IntervalTable {
        name: NWB_TABLE.into(),
        description: "Spans marked in dspk".into(),
        start: epochs.iter().map(|e| e.start_sec + start_sec).collect(),
        stop: epochs.iter().map(|e| e.end_sec + start_sec).collect(),
        tags: Vec::new(),
        columns: vec![
            col("label", |e| e.name.clone()),
            col("kind", |e| e.kind.clone()),
            col("notes", |e| e.notes.clone()),
            col(NWB_ID, |e| e.id.clone()),
        ],
    };
    write_intervals(recording, &table)
        .map_err(|e| DspError::Io(format!("{}: {e}", crate::paths::short_path(recording))))?;
    Ok(recording.to_path_buf())
}

/// `recording`'s epochs from its `/intervals/epochs`, when dspk wrote that table.
fn load_nwb(recording: &Path, start_sec: f64) -> DspResult<Option<Vec<EpochDoc>>> {
    if !nwb_epochs_are_dspks(recording) {
        return Ok(None);
    }
    let Some(t) = read_interval_table(recording, NWB_TABLE).map_err(|e| DspError::Io(e.to_string()))? else {
        return Ok(None);
    };
    let column = |name: &str| t.columns.iter().find(|(n, _)| n == name).map(|(_, v)| v.clone()).unwrap_or_default();
    let (label, kind, notes, id) = (column("label"), column("kind"), column("notes"), column(NWB_ID));
    let at = |v: &[String], i: usize| v.get(i).cloned().unwrap_or_default();
    Ok(Some(
        t.start
            .iter()
            .zip(&t.stop)
            .enumerate()
            .map(|(i, (&a, &b))| EpochDoc {
                id: at(&id, i),
                recording: recording.to_path_buf(),
                name: at(&label, i),
                kind: Some(at(&kind, i)).filter(|k| !k.is_empty()).unwrap_or_else(|| "other".into()),
                start_sec: a - start_sec,
                end_sec: b - start_sec,
                notes: at(&notes, i),
            })
            .collect(),
    ))
}

/// `epochs` as the `epochs` group of `recording`'s derived store.
fn save_derived(recording: &Path, epochs: &[EpochDoc]) -> DspResult<PathBuf> {
    let dir = super::ensure(recording, &[])?;
    super::check_form(&dir, "/epochs", &EPOCHS_FORM)?;
    let group = dir.join("epochs");
    if group.exists() {
        std::fs::remove_dir_all(&group)
            .map_err(|e| DspError::Io(format!("{}: {e}", crate::paths::short_path(&group))))?;
    }
    let store = open_rw_store(&dir)?;
    let list = |f: fn(&EpochDoc) -> String| Value::Array(epochs.iter().map(|e| json!(f(e))).collect());
    let mut attrs = Map::new();
    attrs.insert("dspk_epochs".into(), json!(EPOCHS_VERSION));
    attrs.insert("ids".into(), list(|e| e.id.clone()));
    attrs.insert("names".into(), list(|e| e.name.clone()));
    attrs.insert("kinds".into(), list(|e| e.kind.clone()));
    attrs.insert("notes".into(), list(|e| e.notes.clone()));
    write_group(&store, &dir, "/epochs", attrs)?;
    let n = [epochs.len()];
    write_array_f64(
        &store,
        &dir,
        "/epochs/start_s",
        &epochs.iter().map(|e| e.start_sec).collect::<Vec<_>>(),
        &n,
        &["epochs"],
        Map::new(),
    )?;
    write_array_f64(
        &store,
        &dir,
        "/epochs/end_s",
        &epochs.iter().map(|e| e.end_sec).collect::<Vec<_>>(),
        &n,
        &["epochs"],
        Map::new(),
    )?;
    Ok(dir)
}

/// `recording`'s saved epochs: in `home` (an NWB table dspk wrote), else the derived store's
/// `epochs` group; none when there are none.
pub fn load(recording: &Path, home: Home) -> DspResult<Vec<EpochDoc>> {
    if let Home::Nwb { start_sec } = home
        && let Some(epochs) = load_nwb(recording, start_sec)?
    {
        return Ok(epochs);
    }
    let dir = super::derived_store(recording);
    if !has_array(&dir, "/epochs/start_s") {
        return Ok(Vec::new());
    }
    super::check_form(&dir, "/epochs", &EPOCHS_FORM)?;
    let attrs = read_node_attributes(&dir, "/epochs").unwrap_or_default();
    let text = |key: &str, i: usize| {
        attrs.get(key).and_then(|v| v.get(i)).and_then(Value::as_str).unwrap_or_default().to_string()
    };
    let (start, end) =
        (read_array::<f64>(&dir, "/epochs/start_s")?.data, read_array::<f64>(&dir, "/epochs/end_s")?.data);
    Ok(start
        .iter()
        .zip(&end)
        .enumerate()
        .map(|(i, (&a, &b))| EpochDoc {
            id: text("ids", i),
            recording: recording.to_path_buf(),
            name: text("names", i),
            kind: Some(text("kinds", i)).filter(|k| !k.is_empty()).unwrap_or_else(|| "other".into()),
            start_sec: a,
            end_sec: b,
            notes: text("notes", i),
        })
        .collect())
}

/// The spans the recording file holds itself (an NWB Zarr's `/intervals`: trials, stimuli), as
/// epochs of its own seconds; dspk's own there are read by [`load`]. `start_sec`: the recording's
/// start in seconds of the file's session.
pub fn of_file(recording: &Path, start_sec: f64) -> Vec<EpochDoc> {
    let intervals = neuro_io::nwb::read::intervals::read_intervals(recording).unwrap_or_else(|e| {
        tracing::warn!("NWB intervals of {}: {e}", recording.display());
        Vec::new()
    });
    if intervals.is_empty() {
        return Vec::new();
    }
    let dspks = nwb_epochs_are_dspks(recording);
    intervals
        .into_iter()
        .filter(|i| !(dspks && i.table == NWB_TABLE) && i.stop_sec > start_sec)
        .map(|i| {
            // `epochs`: epoch, `trials`: trial. The type; named after the table and row
            let kind = i.table.strip_suffix('s').unwrap_or(&i.table).to_string();
            EpochDoc {
                id: String::new(),
                recording: recording.to_path_buf(),
                name: format!("{kind} {}", i.row + 1),
                kind,
                start_sec: (i.start_sec - start_sec).max(0.0),
                end_sec: i.stop_sec - start_sec,
                notes: format!("NWB /intervals/{} row {}", i.table, i.row),
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn epoch(id: &str, rec: &Path, name: &str) -> EpochDoc {
        EpochDoc {
            id: id.into(),
            recording: rec.to_path_buf(),
            name: name.into(),
            kind: "stimulus".into(),
            start_sec: 1.25,
            end_sec: 2.5,
            notes: "60 dB".into(),
        }
    }

    #[test]
    fn epochs_round_trip_in_the_derived_store() {
        let dir = std::env::temp_dir().join(format!("dspk_epochs_{}", std::process::id()));
        let rec = dir.join("rec.bin");
        std::fs::create_dir_all(&dir).unwrap();
        assert_eq!(load(&rec, Home::Derived).unwrap(), vec![], "none saved yet");
        let (e, f) = (epoch("e1", &rec, "tone"), epoch("e2", &rec, "tone 2"));
        assert_eq!(save(&rec, &[e, f.clone()], Home::Derived).unwrap(), dir.join("rec.dspk.zarr"));
        assert_eq!(save(&rec, std::slice::from_ref(&f), Home::Derived).unwrap(), dir.join("rec.dspk.zarr"));
        assert_eq!(load(&rec, Home::Derived).unwrap(), vec![f]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn epochs_round_trip_in_an_nwb_store_dspk_made() {
        let dir = std::env::temp_dir().join(format!("dspk_epochs_nwb_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let rec = dir.join("rec.nwb.zarr");
        let store = open_rw_store(&rec).unwrap();
        write_group(&store, &rec, "/", Map::new()).unwrap();
        let home = Home::Nwb { start_sec: 10.0 };
        assert!(!nwb_epochs_are_dspks(&rec));
        assert_eq!(load(&rec, home).unwrap(), vec![], "none saved yet");
        let e = epoch("e1", &rec, "tone");
        assert_eq!(save(&rec, std::slice::from_ref(&e), home).unwrap(), rec);
        assert!(nwb_epochs_are_dspks(&rec));
        // Seconds of the session in the file, of the recording in dspk
        let t = read_interval_table(&rec, "epochs").unwrap().unwrap();
        assert_eq!((t.start[0], t.stop[0]), (11.25, 12.5));
        assert_eq!(load(&rec, home).unwrap(), vec![e]);
        assert!(!super::super::derived_store(&rec).exists(), "nothing beside it");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
