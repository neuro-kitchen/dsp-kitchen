//! Commands on the session's timeline: epochs, event sets and where recordings sit.

use std::path::PathBuf;

use super::{Changed, CommandError};
use crate::epoch::{EpochDoc, EventSetDoc, Placement};
use crate::session::SessionDoc;

pub(super) fn set_epoch(doc: &mut SessionDoc, epoch: EpochDoc) -> Result<Changed, CommandError> {
    put_epoch(doc, epoch)?;
    Ok(Changed::Timeline)
}

/// Adds `epoch`, or replaces the one of its id (named and numbered when it is not).
fn put_epoch(doc: &mut SessionDoc, mut epoch: EpochDoc) -> Result<(), CommandError> {
    if !(epoch.start_sec.is_finite()
        && epoch.end_sec.is_finite()
        && epoch.end_sec > epoch.start_sec
        && epoch.start_sec >= 0.0)
    {
        return Err(CommandError::Invalid("an epoch ends after it starts, at or after 0 s".into()));
    }
    if epoch.name.trim().is_empty() {
        epoch.name = format!("{} {}", epoch.kind, doc.epochs.len() + 1);
    }
    if epoch.id.is_empty() {
        epoch.id = (1..)
            .map(|i| format!("e{i}"))
            .find(|id| !doc.epochs.iter().any(|e| e.id == *id))
            .expect("ids are unbounded");
    }
    match doc.epochs.iter_mut().find(|e| e.id == epoch.id) {
        Some(e) => *e = epoch,
        None => doc.epochs.push(epoch),
    }
    doc.epochs.sort_by(|a, b| a.recording.cmp(&b.recording).then(a.start_sec.total_cmp(&b.start_sec)));
    Ok(())
}

pub(super) fn remove_epoch(doc: &mut SessionDoc, id: String) -> Result<Changed, CommandError> {
    let n = doc.epochs.len();
    doc.epochs.retain(|e| e.id != id);
    if doc.epochs.len() == n {
        return Err(CommandError::Invalid(format!("no epoch {id:?}")));
    }
    Ok(Changed::Timeline)
}

/// Every epoch, or none when one is invalid ([`super::apply`] works on a copy).
pub(super) fn set_epochs(doc: &mut SessionDoc, epochs: Vec<EpochDoc>) -> Result<Changed, CommandError> {
    for epoch in epochs {
        put_epoch(doc, epoch)?;
    }
    Ok(Changed::Timeline)
}

pub(super) fn set_event_set(doc: &mut SessionDoc, mut set: EventSetDoc) -> Result<Changed, CommandError> {
    if !(set.tick_height.is_finite() && set.tick_width.is_finite() && set.hue.is_finite()) {
        return Err(CommandError::Invalid("an event set's look must be finite".into()));
    }
    set.tick_height = set.tick_height.clamp(0.05, 1.0);
    set.tick_width = set.tick_width.clamp(0.5, 8.0);
    set.hue = set.hue.rem_euclid(360.0);
    if set.name.trim().is_empty() {
        set.name = format!("events {}", doc.event_sets.len() + 1);
    }
    if set.id.is_empty() {
        set.id = (1..)
            .map(|i| format!("ev{i}"))
            .find(|id| !doc.event_sets.iter().any(|e| e.id == *id))
            .expect("ids are unbounded");
    }
    match doc.event_sets.iter_mut().find(|e| e.id == set.id) {
        Some(e) => *e = set,
        None => doc.event_sets.push(set),
    }
    Ok(Changed::Timeline)
}

pub(super) fn remove_event_set(doc: &mut SessionDoc, id: String) -> Result<Changed, CommandError> {
    let n = doc.event_sets.len();
    doc.event_sets.retain(|e| e.id != id);
    if doc.event_sets.len() == n {
        return Err(CommandError::Invalid(format!("no event set {id:?}")));
    }
    Ok(Changed::Timeline)
}

pub(super) fn place_recording(
    doc: &mut SessionDoc,
    path: PathBuf,
    source: Option<String>,
    start_sec: f64,
) -> Result<Changed, CommandError> {
    if !(start_sec.is_finite() && start_sec >= 0.0) {
        return Err(CommandError::Invalid("a recording starts at or after 0 s".into()));
    }
    match doc.placements.iter_mut().find(|p| p.path == path && p.source == source) {
        Some(p) => p.start_sec = start_sec,
        None => doc.placements.push(Placement { path, source, start_sec }),
    }
    Ok(Changed::Timeline)
}

pub(super) fn unplace_recording(doc: &mut SessionDoc, path: PathBuf) -> Result<Changed, CommandError> {
    doc.placements.retain(|p| p.path != path);
    Ok(Changed::Timeline)
}
