//! The edits nobody had saved when the server a page works in ended. The page still has its log, and
//! the document opened again has the saved one: [`replay`] says what of the first can be made again
//! on the second, [`again`] makes it, and what cannot be made again is [`Kept`] until the user
//! downloads or discards it.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use dspk_app_api::platform::remote;
use dspk_electrophysiology::curation::document::CurationEdit;
use dspk_synapse::curation::CURATION_FILE;
use gpui_kit::Context;
use kitchen_client::{Answer, Caller, DocInfo, Request};

use super::desk::Desk;
use super::{SynapseEvent, SynapseState};
use crate::curation::{Curation, CurationOp};

/// What becomes of the edits a document had when it went.
#[derive(Debug, PartialEq)]
pub(super) enum Replay {
    /// Nothing: they were saved, or are in the document already.
    Nothing,
    /// These are made again, in order.
    Edits(Vec<CurationOp>),
    /// The saved log is not the one they were made after: they are kept aside.
    Diverged,
}

/// A log aside, with edits that are not in the document.
#[derive(Debug, Clone)]
pub(super) struct Kept {
    pub(super) why: String,
    pub(super) log: Curation,
}

/// What to do with the log `was` of a document that went (`was_unsaved`: some of it was not saved),
/// now that it is open again with the log `now`; `now_unsaved`: somebody edited it since, as another
/// page does that made its edits again first.
pub(super) fn replay(was: &Curation, was_unsaved: bool, now: &Curation, now_unsaved: bool) -> Replay {
    if !was_unsaved || was.ops == now.ops {
        return Replay::Nothing;
    }
    if let Some(more) = now.ops.strip_prefix(was.ops.as_slice()) {
        // Everything is there, unless what follows is what had been undone
        let undone = was.undone.last().map(|(op, _)| op);
        return if undone == more.first() { Replay::Diverged } else { Replay::Nothing };
    }
    match was.ops.strip_prefix(now.ops.as_slice()) {
        Some(rest) if !now_unsaved => Replay::Edits(rest.to_vec()),
        _ => Replay::Diverged,
    }
}

/// Makes again, in the document just opened (`info`, its log `now`), what [`replay`] says of `was`.
/// Where the document is then, and why some edits are not in it, when they are not.
pub(super) async fn again(
    desk: &Desk,
    caller: &Caller,
    info: DocInfo,
    now: &Curation,
    (was, was_unsaved): (&Curation, bool),
) -> (DocInfo, Option<String>) {
    let edits = match replay(was, was_unsaved, now, info.unsaved) {
        Replay::Nothing => return (info, None),
        Replay::Diverged => return (info, Some("the curation was changed by something else meanwhile".into())),
        Replay::Edits(edits) => edits,
    };
    let (mut at, all) = (info, edits.len());
    // The units they make may get other ids
    let mut ids = HashMap::new();
    for (done, op) in edits.iter().enumerate() {
        let stopped = |why: String| Some(format!("{done} of {all} edits were made again, then: {why}"));
        let edit = match serde_json::to_value(renamed(op, &ids)) {
            Ok(edit) => edit,
            Err(e) => return (at, stopped(e.to_string())),
        };
        let request = Request::DocApply { doc: at.doc.clone(), edits: vec![edit], if_revision: None };
        match desk.call(caller, request).await {
            Ok(Answer::Applied { info, made }) => {
                at = info;
                let unit = made.first().and_then(|m| m["unit"].as_u64());
                if let (Some(unit), CurationOp::Merge { into, .. } | CurationOp::Split { into, .. }) = (unit, op) {
                    ids.insert(*into, unit as usize);
                }
            }
            Ok(other) => return (at, stopped(format!("unexpected answer {other:?}"))),
            Err(e) => return (at, stopped(e.to_string())),
        }
    }
    (at, None)
}

/// `op` as an edit, its units by the ids they have now.
fn renamed(op: &CurationOp, ids: &HashMap<usize, usize>) -> CurationEdit {
    let id = |unit: &usize| ids.get(unit).copied().unwrap_or(*unit);
    let all = |units: &[usize]| units.iter().map(id).collect();
    match op {
        CurationOp::Label { units, label } => CurationEdit::Label { units: all(units), label: label.clone() },
        CurationOp::Merge { units, .. } => CurationEdit::Merge { units: all(units) },
        CurationOp::Split { unit, spikes, .. } => CurationEdit::Split { unit: id(unit), spikes: spikes.clone() },
        CurationOp::Unmerge { unit } => CurationEdit::Unmerge { unit: id(unit) },
    }
}

impl SynapseState {
    /// Keeps `log` aside: some of its edits are not in the curation of `path`, because of `why`.
    pub(super) fn keep(&mut self, path: &Path, why: String, log: Curation, cx: &mut Context<Self>) {
        self.kept.entry(path.to_path_buf()).or_default().push(Kept { why, log });
        self.kept_changed(path, cx);
    }

    /// Why edits of `path` that nobody saved are kept aside, and how many edits their log has;
    /// `None`: none are. Answered with [`Self::download_kept`] or [`Self::discard_kept`].
    pub fn kept(&self, path: &Path) -> Option<(&str, usize)> {
        let kept = self.kept.get(path)?.first()?;
        Some((&kept.why, kept.log.ops.len()))
    }

    /// Gives the log kept aside as a curation file: a page's download; on the desktop, which has no
    /// server to lose, a file beside the sorting.
    pub fn download_kept(&mut self, path: &Path, cx: &mut Context<Self>) {
        let Some(kept) = self.kept.get(path).and_then(|all| all.first()) else { return };
        let bytes = serde_json::to_vec_pretty(&kept.log.file()).unwrap_or_default();
        let given = if cfg!(target_family = "wasm") {
            remote::download(CURATION_FILE, &bytes, "application/json").map(|()| CURATION_FILE.to_string())
        } else {
            let file = beside(path);
            std::fs::write(&file, &bytes).map(|()| file.display().to_string()).map_err(Into::into)
        };
        match given {
            Ok(file) => {
                self.drop_kept(path, cx);
                self.say(format!("{file} has the edits: as {CURATION_FILE} in {} it is read", path.display()), cx);
            }
            Err(e) => self.say(format!("The edits were not written out: {e:#}"), cx),
        }
    }

    /// Throws away the log kept aside.
    pub fn discard_kept(&mut self, path: &Path, cx: &mut Context<Self>) {
        self.drop_kept(path, cx);
        self.say("The edits that could not be made again were discarded", cx);
    }

    fn drop_kept(&mut self, path: &Path, cx: &mut Context<Self>) {
        if let Some(all) = self.kept.get_mut(path) {
            all.remove(0);
            if all.is_empty() {
                self.kept.remove(path);
            }
        }
        self.kept_changed(path, cx);
    }

    fn kept_changed(&mut self, path: &Path, cx: &mut Context<Self>) {
        cx.emit(SynapseEvent::Curated(path.to_path_buf()));
        cx.notify();
    }
}

/// A file beside the sorting at `path` that is not there yet.
fn beside(path: &Path) -> PathBuf {
    let name = path.file_name().unwrap_or(path.as_os_str()).to_string_lossy();
    let numbered = |n: usize| path.with_file_name(format!("{name}.unsaved-{n}.json"));
    (1..).map(numbered).find(|file| !file.exists()).unwrap_or_else(|| numbered(0))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn label(unit: usize) -> CurationOp {
        CurationOp::Label { units: vec![unit], label: "good".into() }
    }

    fn log(ops: &[CurationOp]) -> Curation {
        let mut log = Curation::default();
        ops.iter().for_each(|op| log.push(op.clone()));
        log
    }

    #[test]
    fn edits_after_the_saved_log_are_made_again() {
        let (saved, was) = (log(&[label(1)]), log(&[label(1), label(2), label(3)]));
        assert_eq!(replay(&was, true, &saved, false), Replay::Edits(vec![label(2), label(3)]));
        assert_eq!(replay(&was, true, &log(&[]), false), Replay::Edits(was.ops.clone()), "nothing was ever saved");
    }

    #[test]
    fn edits_the_saved_log_does_not_lead_to_are_kept() {
        let was = log(&[label(1), label(2)]);
        assert_eq!(replay(&was, true, &log(&[label(5)]), false), Replay::Diverged);
        // Somebody works in it already: ours would go after theirs without a question
        assert_eq!(replay(&was, true, &log(&[label(1)]), true), Replay::Diverged);
        assert_eq!(replay(&was, true, &log(&[label(1), label(5)]), true), Replay::Diverged);
        // A saved edit undone, and the undo not saved
        let mut undone = was.clone();
        undone.undo();
        assert_eq!(replay(&undone, true, &was, false), Replay::Diverged);
    }

    #[test]
    fn nothing_unsaved_is_nothing_to_make_again() {
        let was = log(&[label(1), label(2)]);
        assert_eq!(replay(&was, false, &log(&[label(5)]), false), Replay::Nothing);
        // Saved just before the server went, or made again by another page
        assert_eq!(replay(&was, true, &was, false), Replay::Nothing);
        assert_eq!(replay(&was, true, &log(&[label(1), label(2), label(3)]), true), Replay::Nothing);
    }

    #[test]
    fn an_edit_made_again_names_the_units_as_they_are_now() {
        let ids = HashMap::from([(8, 12)]);
        let merge = CurationOp::Merge { units: vec![5, 8], into: 9 };
        assert_eq!(renamed(&merge, &ids), CurationEdit::Merge { units: vec![5, 12] });
        assert_eq!(renamed(&CurationOp::Unmerge { unit: 8 }, &ids), CurationEdit::Unmerge { unit: 12 });
    }
}
