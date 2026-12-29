//! What a session derives from a recording lives in one Zarr store next to it,
//! `<recording>.dspk.zarr`, organized in groups as dspk's other Zarr outputs (`.nwb.zarr`,
//! `.sorting.zarr`), instead of many files beside the data:
//!
//! ```text
//! rec.bin
//! rec.dspk.zarr/               root attributes: dspk_derived (version), recording, nwb_session
//!                              (the session's metadata as filled in: [`session_meta`])
//!   epochs/                    start_s, end_s; ids, names, kinds, notes as attributes ([`epochs`])
//!   events/<name>/             an event set: channel, onset_sample, offset_sample, peak_sample,
//!                              peak_value; sample rate and channel names as attributes ([`events`])
//! ```
//!
//! Sortings stay in their own stores (`.sorting.zarr`, Phy folders, NWB), as those formats lay out.
//! Python reads every group with `zarr.open`.

pub mod epochs;
pub mod events;
pub mod session_meta;

use std::path::{Path, PathBuf};

use dspk::io::container::zarr::{open_rw_store, read_node_json, write_group};
use dspk_ops::base::DspResult;
use serde_json::{Map, json};

pub use crate::derived_names::{derived_store, events_dir, events_group, stem};

/// Format version of the store (`dspk_derived` attribute).
pub const DERIVED_VERSION: u32 = 1;

/// Creates the store's root group (and `groups` under it, e.g. `"/events"`) when missing.
pub fn ensure(recording: &Path, groups: &[&str]) -> DspResult<PathBuf> {
    let dir = derived_store(recording);
    let store = open_rw_store(&dir)?;
    if read_node_json(&dir, "/").is_none() {
        let mut attrs = Map::new();
        attrs.insert("dspk_derived".into(), json!(DERIVED_VERSION));
        attrs.insert("recording".into(), json!(recording.file_name().map(|n| n.to_string_lossy().into_owned())));
        write_group(&store, &dir, "/", attrs)?;
    }
    for g in groups {
        if read_node_json(&dir, g).is_none() {
            write_group(&store, &dir, g, Map::new())?;
        }
    }
    Ok(dir)
}
