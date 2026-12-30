//! What a session derives from a recording, in a browser: there is no folder next to the
//! recording to keep it in, so nothing is read and saving says so. The names are those of the
//! desktop module (`derived/`).

use std::path::{Path, PathBuf};

use dspk_ops::base::{DspError, DspResult};

pub use crate::derived_names::{derived_store, events_dir, events_group, stem};

fn no_files(what: &str) -> DspError {
    DspError::UnsupportedFormat(format!("{what} cannot be saved from a browser yet"))
}

pub fn ensure(_recording: &Path, _groups: &[&str]) -> DspResult<PathBuf> {
    Err(no_files("derived data"))
}

/// The session metadata, in a browser: nothing kept, the file's own not read (saving says so).
pub mod session_meta {
    use super::*;
    use crate::session_meta::SessionMetadata;

    pub use crate::derived_names::ATTRIBUTE;

    pub fn read(_recording: &Path) -> SessionMetadata {
        SessionMetadata::default()
    }

    pub fn write(_recording: &Path, _meta: &SessionMetadata) -> DspResult<PathBuf> {
        Err(no_files("the session's metadata"))
    }

    pub fn from_nwb_zarr(_dir: &Path) -> SessionMetadata {
        SessionMetadata::default()
    }
}

pub mod epochs {
    use super::*;
    use crate::epoch::EpochDoc;

    pub use crate::derived_names::Home;

    pub fn save(_recording: &Path, _epochs: &[EpochDoc], _home: Home) -> DspResult<PathBuf> {
        Err(no_files("epochs"))
    }

    /// No epochs are stored for a recording in a browser.
    pub fn load(_recording: &Path, _home: Home) -> DspResult<Vec<EpochDoc>> {
        Ok(Vec::new())
    }

    pub fn nwb_epochs_are_dspks(_nwb: &Path) -> bool {
        false
    }
}

pub mod events {
    use super::*;

    pub use crate::derived_names::Event;

    pub fn tables(_recording: &Path) -> Vec<PathBuf> {
        Vec::new()
    }

    pub fn read(_dir: &Path) -> DspResult<Vec<Event>> {
        Ok(Vec::new())
    }
}
