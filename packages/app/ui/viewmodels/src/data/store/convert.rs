//! The convert offer (plan 68, row 3): a recording dspk can convert (SpikeGLX, a raw `.bin`)
//! opens as it is, and Explore asks once whether to make an NWB Zarr copy beside it. Never forced:
//! the original is never written; "Keep as it is" is remembered in the project's session.

use std::path::{Path, PathBuf};

use gpui_kit::Context;
#[cfg(not(target_family = "wasm"))]
use kitchen_shell::project::ProjectFile;

use super::{AppEvent, Store};

/// What Explore offers for the open recording.
#[derive(Clone, Debug, PartialEq)]
pub enum ConvertOffer {
    /// Convert `recording` to an NWB Zarr store at `to`.
    Convert { recording: PathBuf, to: PathBuf },
    /// The project already has `converted`, made from `recording`: open it instead.
    OpenConverted { recording: PathBuf, converted: PathBuf },
}

impl ConvertOffer {
    /// The recording the offer is about.
    pub fn recording(&self) -> &Path {
        match self {
            Self::Convert { recording, .. } | Self::OpenConverted { recording, .. } => recording,
        }
    }
}

/// A recording's name as the session keeps it (its file name: the project is its folder).
fn key(recording: &Path) -> String {
    recording.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
}

/// The NWB Zarr copy the project lists as made from `recording`, when it is still there.
#[cfg(not(target_family = "wasm"))]
fn converted_of(recording: &Path) -> Option<PathBuf> {
    let layout = crate::data::jobs::project_of(recording);
    let project = ProjectFile::read(&layout)?;
    let rec = ProjectFile::relative(&layout, recording);
    project
        .results
        .iter()
        .filter(|r| r.kind == "recording" && r.from.contains(&rec))
        .map(|r| ProjectFile::resolve(&layout, &r.path))
        .rfind(|p| p.exists())
}

/// Whether `recording` is an NWB Zarr dspk made (listed in its project as a `recording` made by
/// dspk): dspk writes its epochs into it. Never one the user brought.
#[cfg(not(target_family = "wasm"))]
fn made_by_dspk(recording: &Path) -> bool {
    let layout = crate::data::jobs::project_of(recording);
    let Some(project) = ProjectFile::read(&layout) else { return false };
    let rec = ProjectFile::relative(&layout, recording);
    project.results.iter().any(|r| r.kind == "recording" && r.path == rec && r.made_by.starts_with("dspk"))
}

impl Store {
    /// Where `recording`'s epochs are kept: its own `/intervals/epochs` when dspk made it, else
    /// `<recording>.dspk.zarr` beside it.
    pub(super) fn epochs_home(&self, recording: &Path) -> crate::data::epochs::Home {
        use crate::data::epochs::Home;
        #[cfg(not(target_family = "wasm"))]
        if made_by_dspk(recording) {
            let start_sec = self
                .recording
                .iter()
                .chain(&self.loaded)
                .find(|r| r.path.as_deref() == Some(recording))
                .map_or(0.0, |r| r.sources.get(&r.sources.default_entry().id.clone()).start_time_sec);
            return Home::Nwb { start_sec };
        }
        Home::Derived
    }

    /// What to offer for `recording` once it is open (none for Zarr, other formats, a page, or a
    /// recording the user keeps as it is).
    pub(super) fn offer_convert(&mut self, recording: &Path, cx: &mut Context<Self>) {
        #[cfg(not(target_family = "wasm"))]
        let offer = if self.doc.keep_original.contains(&key(recording)) {
            None
        } else if let Some(converted) = converted_of(recording) {
            Some(ConvertOffer::OpenConverted { recording: recording.to_path_buf(), converted })
        } else if crate::data::convert::convertible(recording) {
            let to = crate::data::convert::nwb_path(recording);
            Some(ConvertOffer::Convert { recording: recording.to_path_buf(), to })
        } else {
            None
        };
        #[cfg(target_family = "wasm")]
        let offer = None;
        if self.convert_offer != offer {
            self.convert_offer = offer;
            cx.emit(AppEvent::ConvertOffer);
        }
    }

    /// "Not now": the offer goes until the recording is opened again.
    pub fn dismiss_convert(&mut self, cx: &mut Context<Self>) {
        self.convert_offer = None;
        cx.emit(AppEvent::ConvertOffer);
    }

    /// "Keep as it is": never offered again for this recording in this project.
    pub fn keep_original(&mut self, cx: &mut Context<Self>) {
        if let Some(offer) = self.convert_offer.take() {
            let name = key(offer.recording());
            if !self.doc.keep_original.contains(&name) {
                self.doc.keep_original.push(name);
                self.save_document();
            }
            cx.emit(AppEvent::ConvertOffer);
        }
    }

    /// Takes the offer: opens the converted copy, or asks where to write a new one
    /// ([`Self::convert_asking`]; the dialog then calls [`Self::convert_to`]).
    pub fn accept_convert(&mut self, cx: &mut Context<Self>) {
        match self.convert_offer.clone() {
            Some(ConvertOffer::OpenConverted { converted, .. }) => {
                self.convert_offer = None;
                cx.emit(AppEvent::ConvertOffer);
                self.open(converted, cx);
            }
            Some(ConvertOffer::Convert { .. }) => {
                self.convert_asking = true;
                cx.emit(AppEvent::ConvertOffer);
            }
            None => {}
        }
    }

    /// The dialog closed without converting.
    pub fn cancel_convert(&mut self, cx: &mut Context<Self>) {
        self.convert_asking = false;
        cx.emit(AppEvent::ConvertOffer);
    }

    /// Converts the offered recording into `folder` (its folder: beside it). A job, cancellable;
    /// the copy is listed in the original's project (kind `recording`, made from it) and in the
    /// copy's own when it is another folder, then opened.
    pub fn convert_to(&mut self, folder: PathBuf, cx: &mut Context<Self>) {
        let Some(ConvertOffer::Convert { recording, to }) = self.convert_offer.clone() else { return };
        self.convert_asking = false;
        #[cfg(not(target_family = "wasm"))]
        {
            let to = folder.join(to.file_name().unwrap_or_default());
            if to.exists() {
                self.set_status(format!("{} is already there: open it, or pick another folder", to.display()), cx);
                cx.emit(AppEvent::ConvertOffer);
                return;
            }
            let name = crate::data::jobs::file_name(&to);
            let started = self.start_job(
                format!("Converting to {name}"),
                {
                    let (recording, to) = (recording.clone(), to.clone());
                    move |send| crate::data::convert::to_nwb_zarr(recording, to, send)
                },
                {
                    let recording = recording.clone();
                    move |store: &mut Store, out: PathBuf, cx: &mut Context<Store>| {
                        crate::data::jobs::record_result(&recording, &out, "recording");
                        if out.parent() != recording.parent() {
                            crate::data::jobs::record_result_in(&out, &recording, &out, "recording");
                        }
                        store.set_status(format!("Converted: {name} (the original is unchanged)"), cx);
                        store.open(out, cx);
                    }
                },
                cx,
            );
            if started {
                self.convert_offer = None;
            }
        }
        #[cfg(target_family = "wasm")]
        let _ = (recording, to, folder);
        cx.emit(AppEvent::ConvertOffer);
    }
}
