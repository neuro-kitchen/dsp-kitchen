//! What a core's folder holds (`sources`), what a recording is (`source.describe`), and its samples
//! (`source.range`).

use std::path::{Path, PathBuf};
use std::sync::Arc;

use dspk::io::SourceKind;
use kitchen_client::{Reply, RuntimeError, SourceEntry};
use kitchen_contract::{Format, Type};
use serde_json::{Value, json};

use crate::failed;
use crate::plug::Plug;
use crate::recordings::Recordings;

/// The type of a recording: a shared one of kitchen's standard.
pub(crate) const RECORDING: &str = "signal";

/// The raw binary format takes any file with a description of its name beside it, the description
/// itself too: these are the recordings among them.
const RAW: &str = "raw";
const RAW_FILES: [&str; 3] = ["bin", "dat", "raw"];

/// The recordings under `folder` and the plugs' files, by path. Hidden files and folders and links
/// that lead out are left out, and a store (a Zarr folder) is one source: nothing in it is listed.
pub(crate) fn list(folder: &Path, plugs: &[Arc<dyn Plug>], recordings: &Recordings) -> Reply<Vec<SourceEntry>> {
    let folder = folder.canonicalize().map_err(|e| RuntimeError::Io(format!("{}: {e}", folder.display())))?;
    let mut found = walk(&folder, |path| {
        let what = plugs.iter().find_map(|p| p.source(path)).or_else(|| {
            let format = recordings.reads(path)?.name();
            let beside_one = format == RAW && !RAW_FILES.iter().any(|e| path.extension().is_some_and(|x| x == *e));
            (!beside_one).then(|| (Type::new(RECORDING), Format(format.into())))
        });
        let (ty, format) = what?;
        let path = path.strip_prefix(&folder).unwrap_or(path).to_string_lossy().into_owned();
        Some(SourceEntry { path, ty, format })
    });
    found.sort_by(|a, b| a.path.cmp(&b.path));
    Ok(found)
}

/// What `take` gives for the files and folders under `folder` (canonical), as [`list`] goes through
/// them: a folder it takes is not entered.
pub(crate) fn walk<T>(folder: &Path, mut take: impl FnMut(&Path) -> Option<T>) -> Vec<T> {
    let mut found = Vec::new();
    let mut folders = vec![folder.to_path_buf()];
    while let Some(dir) = folders.pop() {
        // One that may not be read is as if it were empty
        let Ok(entries) = std::fs::read_dir(&dir) else { continue };
        for path in entries.flatten().map(|e| e.path()) {
            if path.file_name().is_none_or(|n| n.to_string_lossy().starts_with('.')) || leads_away(folder, &path) {
                continue;
            }
            if let Some(taken) = take(&path) {
                found.push(taken);
            } else if path.is_dir() && !is_store(&path) {
                folders.push(path);
            }
        }
    }
    found
}

/// Whether `path` is a link out of `folder`, or back to a folder it is in (which would go round).
fn leads_away(folder: &Path, path: &Path) -> bool {
    if !path.is_symlink() {
        return false;
    }
    let to: Option<PathBuf> = path.canonicalize().ok();
    to.is_none_or(|to| !to.starts_with(folder) || path.starts_with(&to))
}

pub(crate) fn is_store(path: &Path) -> bool {
    path.extension().is_some_and(|e| e == "zarr")
        || ["zarr.json", ".zgroup", ".zarray"].iter().any(|f| path.join(f).exists())
}

/// The signals of the recording at `path`.
pub(crate) fn describe(path: &Path, recordings: &Recordings) -> Reply<Value> {
    let format = recordings.format(path)?.name();
    let (sources, default) = recordings.sources(path)?;
    let sources: Vec<Value> = sources
        .iter()
        .map(|s| {
            json!({
                "id": s.id,
                "name": s.name,
                "electrical": s.kind == SourceKind::Electrical,
                "channels": s.channels,
                "samples": s.samples,
                "sample_rate_hz": s.sample_rate.rate_hz(),
                "seconds": s.duration_sec(),
                "stored_as": s.format.name(),
                "unit": s.unit.symbol(),
            })
        })
        .collect();
    Ok(json!({ "type": RECORDING, "format": format, "signals": sources, "default": default }))
}

/// The samples of `size` = [channels, samples] from `start` = [channel, sample] of the signal
/// `source` (`""`: its default): `f32`, a channel after the other, in the signal's unit.
pub(crate) fn range(
    path: &Path,
    source: &str,
    start: &[u64],
    size: &[u64],
    recordings: &Recordings,
) -> Reply<(String, Vec<u8>)> {
    let (&[channel, sample], &[channels, samples]) = (start, size) else {
        return Err(RuntimeError::Invalid("a recording's region is [channel, sample] and [channels, samples]".into()));
    };
    let recording = recordings.stored(path, source)?;
    let info = recording.info();
    let (total, length) = (info.channel_count() as u64, info.samples);
    let ends = (channel.checked_add(channels), sample.checked_add(samples));
    let (Some(last), Some(end)) = ends else {
        return Err(RuntimeError::Invalid("the region is past the end".into()));
    };
    if last > total || end > length {
        return Err(RuntimeError::Invalid(format!("the recording has {total} channels of {length} samples")));
    }
    let wanted: Vec<usize> = (channel..last).map(|c| c as usize).collect();
    let mut values = vec![0.0f32; (channels * samples) as usize];
    recording.read(&wanted, sample..end, &mut values).map_err(failed)?;
    Ok(("f32".into(), values.iter().flat_map(|v| v.to_le_bytes()).collect()))
}
