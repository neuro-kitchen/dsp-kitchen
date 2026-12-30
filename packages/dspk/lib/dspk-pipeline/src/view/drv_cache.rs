//! The files `dspk serve` keeps of the chains it made for pages, within a total size.
//!
//! A chain asked by its ops has its overview (`.minmax`) and its tiles (`.tiles`) in
//! `<folder>/.dspk/cache/<recording>/drv/`, named by its signature; nothing else
//! says who used them. [`DrvCache`] deletes the ones used longest ago once they are past its
//! limit ([`files_to_prune`]), when a recording is opened and when a chain makes a new file.
//!
//! - Only files named by a signature: a desktop session's chains have UUIDs in the same folder
//!   (its own `prune_drv` deletes those), and the recordings' overviews are in `raw/`.
//! - Never a file in use: by a chain of this process ([`DrvInUse`]), or by another process, which
//!   holds its tiles' lock.
//! - A file's last use is its modification time, set when a chain opens it and when it lets it go.

use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::SystemTime;

use kitchen_threads::lock;

use super::chains::SIGNATURE_ID_BYTES;

/// The most the files take by default.
pub const DRV_CACHE_BYTES: u64 = 10 << 30;

/// Whether `name` is an overview or tiles of a chain named by its signature
/// ([`signature_id`](super::chains::signature_id)).
fn named_by_signature(name: &str) -> bool {
    let Some((id, _)) = name.split_once("_drv_") else { return false };
    id.len() == 2 * SIGNATURE_ID_BYTES
        && id.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
        && (name.ends_with(".minmax") || name.ends_with(".tiles"))
}

/// A derived file, as [`files_to_prune`] weighs it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DrvFile {
    pub path: PathBuf,
    /// The room it takes on disk.
    pub bytes: u64,
    pub last_use: SystemTime,
    /// An open chain has it.
    pub in_use: bool,
}

/// The files of `files` to delete so that all of them take at most `limit` bytes: the ones used
/// longest ago first, never one in use (those count, so the rest may still be past the limit).
pub fn files_to_prune(files: &[DrvFile], limit: u64) -> Vec<&DrvFile> {
    let mut total: u64 = files.iter().map(|f| f.bytes).sum();
    let mut free: Vec<&DrvFile> = files.iter().filter(|f| !f.in_use).collect();
    free.sort_by(|a, b| (a.last_use, &a.path).cmp(&(b.last_use, &b.path)));
    free.into_iter()
        .take_while(|f| {
            let over = total > limit;
            if over {
                total -= f.bytes;
            }
            over
        })
        .collect()
}

/// The derived files of the recordings a server opened, kept within a total size.
pub struct DrvCache {
    limit: u64,
    /// The `.dspk/cache` folders of the recordings opened.
    folders: Mutex<BTreeSet<PathBuf>>,
    /// The files open chains have, and how many chains have each.
    in_use: Mutex<HashMap<PathBuf, usize>>,
}

impl DrvCache {
    /// Files of at most `limit` bytes in all ([`DRV_CACHE_BYTES`] unless there is a reason
    /// otherwise).
    pub fn new(limit: u64) -> Arc<Self> {
        Arc::new(Self { limit, folders: Mutex::default(), in_use: Mutex::default() })
    }

    /// The recording at `path` was opened: the files beside it count too, and the ones past the
    /// limit go. Returns the bytes freed.
    pub fn opened(&self, path: &Path) -> u64 {
        if let Some(folder) = dspk::view::cache_dir(path).parent() {
            self.add_folder(folder);
        }
        self.prune()
    }

    /// Deletes the files that a session left beside `recording`: those named after a view of a
    /// session (`<view>_drv_*`) that is not in `keep`, its views now. A chain known by its signature
    /// alone (a server's, a core's) is not a session's: its files stay, for [`Self::prune`] to count.
    /// Returns the bytes freed. A file still mapped is unlinked only, as its chain may be alive.
    pub fn prune_session(recording: &Path, keep: &[String]) -> u64 {
        // As the file of a view is named
        let named = |view: &String| {
            let path = dspk::view::drv_pyramid_path(recording, "main", view);
            let name = path.file_name()?.to_string_lossy().into_owned();
            name.split_once("_drv_").map(|(id, _)| id.to_string())
        };
        let keep: BTreeSet<String> = keep.iter().filter_map(named).collect();
        let Ok(entries) = std::fs::read_dir(dspk::view::cache_dir(recording).join("drv")) else { return 0 };
        let mut freed = 0;
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            let Some((id, _)) = name.split_once("_drv_") else { continue };
            if keep.contains(id) || named_by_signature(&name) {
                continue;
            }
            let bytes = entry.metadata().map_or(0, |m| m.len());
            if std::fs::remove_file(entry.path()).is_ok() {
                freed += bytes;
            }
        }
        freed
    }

    fn add_folder(&self, folder: &Path) {
        // One spelling per folder; one that does not exist holds nothing
        if let Ok(folder) = folder.canonicalize() {
            lock(&self.folders).insert(folder);
        }
    }

    /// Marks the files of the chain whose overview is at `overview` (`<cache>/<recording>/drv/…`)
    /// as in use until the answer is dropped. Asked before they are opened, so they are not
    /// deleted in between.
    pub(super) fn using(self: &Arc<Self>, overview: &Path) -> DrvInUse {
        let folder = overview.ancestors().nth(3);
        let overview = match overview.parent().zip(overview.file_name()) {
            Some((dir, name)) => {
                // Made now, so the path is the one [`Self::prune`] lists
                let _ = std::fs::create_dir_all(dir);
                dir.canonicalize().map_or_else(|_| overview.to_path_buf(), |dir| dir.join(name))
            }
            None => overview.to_path_buf(),
        };
        if let Some(folder) = folder {
            self.add_folder(folder);
        }
        let files = [overview.with_extension("tiles"), overview];
        let mut in_use = lock(&self.in_use);
        for file in &files {
            *in_use.entry(file.clone()).or_default() += 1;
        }
        let new = files.iter().any(|f| !f.exists());
        drop(in_use);
        DrvInUse { cache: self.clone(), files, new }
    }

    /// Deletes the files used longest ago until all take at most the limit. Returns the bytes
    /// freed.
    pub fn prune(&self) -> u64 {
        // Held to the end: no chain opens a file, or lets one go, meanwhile
        let in_use = lock(&self.in_use);
        let folders = lock(&self.folders).clone();
        let files: Vec<DrvFile> = folders.iter().flat_map(|f| signature_files(f, &in_use)).collect();
        let mut freed = 0;
        for file in files_to_prune(&files, self.limit) {
            match std::fs::remove_file(&file.path) {
                Ok(()) => freed += file.bytes,
                Err(e) => tracing::warn!("cannot delete {}: {e}", file.path.display()),
            }
        }
        if freed > 0 {
            tracing::info!("freed {} MB of processed views used longest ago", freed >> 20);
        }
        freed
    }
}

/// The files of one open chain ([`DrvCache::using`]): in use as long as this lives.
pub(super) struct DrvInUse {
    cache: Arc<DrvCache>,
    files: [PathBuf; 2],
    new: bool,
}

impl DrvInUse {
    /// The chain has its files open: this is their last use so far. Whether it made one of them.
    pub(super) fn opened(&self) -> bool {
        self.files.iter().for_each(|f| used_now(f));
        self.new
    }
}

impl Drop for DrvInUse {
    fn drop(&mut self) {
        let mut in_use = lock(&self.cache.in_use);
        for file in &self.files {
            used_now(file);
            if let Some(chains) = in_use.get_mut(file) {
                *chains -= 1;
                if *chains == 0 {
                    in_use.remove(file);
                }
            }
        }
    }
}

/// Notes that `file` is used now (nothing for one that does not exist).
fn used_now(file: &Path) {
    let _ = std::fs::File::options().write(true).open(file).and_then(|f| f.set_modified(SystemTime::now()));
}

/// The files named by a signature in the `drv` folder of every recording of `folder` (a
/// `.dspk/cache`). Links are not followed.
fn signature_files(folder: &Path, in_use: &HashMap<PathBuf, usize>) -> Vec<DrvFile> {
    let mut out = Vec::new();
    let Ok(recordings) = std::fs::read_dir(folder) else { return out };
    for recording in recordings.flatten().filter(|e| e.file_type().is_ok_and(|t| t.is_dir())) {
        let drv = recording.path().join("drv");
        if !drv.symlink_metadata().is_ok_and(|m| m.is_dir()) {
            continue;
        }
        let Ok(entries) = std::fs::read_dir(&drv) else { continue };
        for entry in entries.flatten() {
            let Ok(meta) = entry.metadata() else { continue };
            if !meta.is_file() || !named_by_signature(&entry.file_name().to_string_lossy()) {
                continue;
            }
            let path = entry.path();
            out.push(DrvFile {
                bytes: disk_bytes(&meta),
                last_use: meta.modified().unwrap_or(SystemTime::UNIX_EPOCH),
                in_use: in_use.contains_key(&path) || locked(&path.with_extension("tiles")),
                path,
            });
        }
    }
    out
}

/// Whether a store has the tile file at `path` (it locks it): another process's chain.
fn locked(path: &Path) -> bool {
    let Ok(file) = std::fs::File::options().read(true).write(true).open(path) else { return false };
    matches!(file.try_lock(), Err(std::fs::TryLockError::WouldBlock))
}

/// The room a file takes: overviews and tiles are created sparse, far from their length.
fn disk_bytes(meta: &std::fs::Metadata) -> u64 {
    #[cfg(unix)]
    {
        std::os::unix::fs::MetadataExt::blocks(meta) * 512
    }
    #[cfg(not(unix))]
    {
        meta.len()
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::super::chains::signature_id;
    use super::*;

    const KB: u64 = 1 << 10;

    fn at(secs: u64) -> SystemTime {
        SystemTime::UNIX_EPOCH + Duration::from_secs(secs)
    }

    fn file(name: &str, bytes: u64, used: u64, in_use: bool) -> DrvFile {
        DrvFile { path: name.into(), bytes, last_use: at(used), in_use }
    }

    fn pruned(files: &[DrvFile], limit: u64) -> Vec<&str> {
        files_to_prune(files, limit).into_iter().map(|f| f.path.to_str().unwrap()).collect()
    }

    #[test]
    fn the_files_used_longest_ago_go_first_and_none_in_use() {
        let files = [
            file("new", 10, 40, false),
            file("old", 10, 10, false),
            file("open", 10, 5, true),
            file("mid", 10, 20, false),
        ];
        assert!(pruned(&files, 40).is_empty(), "within the limit");
        assert_eq!(pruned(&files, 39), ["old"]);
        assert_eq!(pruned(&files, 20), ["old", "mid"]);
        assert_eq!(pruned(&files, 0), ["old", "mid", "new"], "the open one stays, past the limit or not");
        assert!(pruned(&[], 0).is_empty());
    }

    #[test]
    fn only_a_chains_overview_or_tiles_named_by_its_signature() {
        let id = signature_id(&[0xab; 32]);
        assert_eq!(id, "abababababababab");
        assert!(named_by_signature(&format!("{id}_drv_main.minmax")));
        assert!(named_by_signature(&format!("{id}_drv_main.tiles")));
        let uuid = dspk::view::new_uuid();
        for other in [format!("{uuid}_drv_main.minmax"), format!("{id}_drv_main.txt"), format!("{id}_main.minmax")] {
            assert!(!named_by_signature(&other), "{other}");
        }
    }

    /// `bytes` written at `path`, last used at `used`.
    fn write(path: &Path, bytes: u64, used: u64) {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, vec![7u8; bytes as usize]).unwrap();
        std::fs::File::options().write(true).open(path).unwrap().set_modified(at(used)).unwrap();
    }

    #[test]
    fn a_folder_is_kept_within_the_limit() {
        let dir = std::env::temp_dir().join(format!("dspk-drv-cache-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let rec = dir.join("a.bin");
        let overview = |rec: &Path, byte: u8| dspk::view::drv_pyramid_path(rec, "main", &signature_id(&[byte; 32]));
        let (first, second, other) =
            (overview(&rec, 1), overview(&rec, 2), overview(&dir.join("b.bin"), 3).with_extension("tiles"));
        let desktop = dspk::view::drv_pyramid_path(&rec, "main", &dspk::view::new_uuid());
        let raw = dspk::view::cache_dir(&rec).join("raw").join("x_main.minmax");
        for (path, used) in [(&first, 1), (&second, 2), (&other, 3), (&desktop, 0), (&raw, 0)] {
            write(path, 256 * KB, used);
        }
        // Three files of 256 KB, one past the limit: the oldest is open, so the next goes
        let cache = DrvCache::new(600 * KB);
        let open = cache.using(&first);
        assert!(cache.opened(&rec) > 0);
        assert!(first.exists() && !second.exists() && other.exists());
        // Let go, it was used last
        drop(open);
        write(&second, 256 * KB, 2);
        write(&overview(&rec, 4), 256 * KB, 1);
        cache.prune();
        assert!(first.exists() && other.exists() && !second.exists());
        // Another process's chain has its tiles locked
        let held = std::fs::File::options().read(true).write(true).open(&other).unwrap();
        held.lock().unwrap();
        let none = DrvCache::new(0);
        none.opened(&rec);
        assert!(other.exists() && !first.exists());
        drop(held);
        none.prune();
        assert!(!other.exists());
        assert!(desktop.exists() && raw.exists(), "a session's chain and the recording's overview stay");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_session_deletes_its_own_files_and_no_servers() {
        let dir = std::env::temp_dir().join(format!("dspk-drv-session-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let rec = dir.join("a.bin");
        let overview = |id: &str| dspk::view::drv_pyramid_path(&rec, "main", id);
        let (kept, gone) = (dspk::view::new_uuid(), dspk::view::new_uuid());
        let server = overview(&signature_id(&[5; 32]));
        for path in [&overview(&kept), &overview("view 2"), &overview(&gone), &server] {
            write(path, 1024, 1);
            write(&path.with_extension("tiles"), 1024, 1);
        }
        assert_eq!(DrvCache::prune_session(&rec, &[kept.clone(), "view 2".into()]), 2048);
        for there in [overview(&kept), overview("view 2"), server] {
            assert!(there.exists() && there.with_extension("tiles").exists(), "{}", there.display());
        }
        assert!(!overview(&gone).exists() && !overview(&gone).with_extension("tiles").exists());
        assert_eq!(DrvCache::prune_session(&dir.join("none.bin"), &[]), 0);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
