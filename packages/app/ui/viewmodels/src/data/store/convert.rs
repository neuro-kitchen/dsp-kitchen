//! The convert offer (plan 68, row 3): a recording dspk can convert (SpikeGLX, a raw `.bin`)
//! opens as it is, and Explore asks once whether to make an NWB Zarr copy beside it. Never forced:
//! the original is never written; "Keep as it is" is remembered in the project's session.

use std::path::{Path, PathBuf};

use dspk_session::command::SessionCommand;
#[cfg(not(target_family = "wasm"))]
use dspk_session::results::{converted_of, made_by_dspk};
use gpui_kit::Context;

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
            let _ = self.execute(SessionCommand::KeepOriginal { name, keep: true }, cx);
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
            let label = format!("Converting to {name}");
            let in_core = self.runs_in_core(&recording);
            let done = {
                let (recording, out) = (recording.clone(), to.clone());
                move |store: &mut Store, _: PathBuf, cx: &mut Context<Store>| {
                    // The core lists it in the original's project itself
                    if !in_core {
                        crate::data::jobs::record_result(&recording, &out, "recording");
                    }
                    if out.parent() != recording.parent() {
                        crate::data::jobs::record_result_in(&out, &recording, &out, "recording");
                    }
                    store.set_status(format!("Converted: {name} (the original is unchanged)"), cx);
                    store.open(out, cx);
                }
            };
            let started = if in_core {
                let start = super::RunStart {
                    method: "recording.convert",
                    body: serde_json::json!({ "recording": recording, "to": to }),
                    doing: label.clone(),
                    made: "/path",
                };
                self.start_run_on([], label, start, done, cx)
            } else {
                self.start_job(label, move |send| crate::data::convert::to_nwb_zarr(recording, to, send), done, cx)
            };
            if started {
                self.convert_offer = None;
            }
        }
        #[cfg(target_family = "wasm")]
        let _ = (recording, to, folder);
        cx.emit(AppEvent::ConvertOffer);
    }
}
