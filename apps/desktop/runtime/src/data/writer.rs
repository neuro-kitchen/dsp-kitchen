//! Files the app keeps (the session, `settings.toml`) written off the UI thread, and not on every
//! change: [`write_later`] hands the bytes to one writer thread, which waits until a file has
//! not changed for [`QUIET`] and then writes its newest bytes (to a temporary name, then renamed,
//! so a crash never leaves half a file). A dragged panel edge or a run of dock toggles is one
//! write. [`flush`] writes what is waiting now (at quit, and in tests).
//!
//! In a browser there is no file system and no thread to spare: the bytes are written at once.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

/// How long a file must stay unchanged before it is written.
pub const QUIET: Duration = Duration::from_millis(400);

#[derive(Default)]
struct Pending {
    /// Per file: its newest bytes and when they were handed over.
    files: HashMap<PathBuf, (Vec<u8>, Instant)>,
    /// Files being written now (a flush waits for them too).
    writing: usize,
}

struct Writer {
    pending: Mutex<Pending>,
    wake: Condvar,
    done: Condvar,
}

fn writer() -> &'static Arc<Writer> {
    static WRITER: OnceLock<Arc<Writer>> = OnceLock::new();
    WRITER.get_or_init(|| {
        let w =
            Arc::new(Writer { pending: Mutex::new(Pending::default()), wake: Condvar::new(), done: Condvar::new() });
        let me = w.clone();
        let spawned = std::thread::Builder::new().name("dspk-file-writer".into()).spawn(move || me.run());
        if let Err(e) = spawned {
            tracing::warn!("no file-writer thread ({e}): files are written when flushed");
        }
        w
    })
}

impl Writer {
    fn lock(&self) -> std::sync::MutexGuard<'_, Pending> {
        self.pending.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn run(&self) {
        let mut p = self.lock();
        loop {
            let now = Instant::now();
            let due: Vec<PathBuf> = p
                .files
                .iter()
                .filter(|(_, (_, at))| now.duration_since(*at) >= QUIET)
                .map(|(k, _)| k.clone())
                .collect();
            if due.is_empty() {
                let wait = p.files.values().map(|(_, at)| QUIET.saturating_sub(now.duration_since(*at))).min();
                p = match wait {
                    Some(d) => self.wake.wait_timeout(p, d).unwrap_or_else(|e| e.into_inner()).0,
                    None => self.wake.wait(p).unwrap_or_else(|e| e.into_inner()),
                };
                continue;
            }
            let batch: Vec<(PathBuf, Vec<u8>)> =
                due.into_iter().filter_map(|k| p.files.remove(&k).map(|(bytes, _)| (k, bytes))).collect();
            p.writing += batch.len();
            drop(p);
            for (path, bytes) in &batch {
                if let Err(e) = write_now(path, bytes) {
                    tracing::warn!("could not save {}: {e}", path.display());
                }
            }
            p = self.lock();
            p.writing -= batch.len();
            self.done.notify_all();
        }
    }
}

/// Writes `bytes` to `path` now: its folder made, a temporary file renamed over it.
pub fn write_now(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(".saving");
    let tmp = PathBuf::from(tmp);
    std::fs::write(&tmp, bytes)?;
    std::fs::rename(&tmp, path)
}

/// Writes `bytes` to `path` off the UI thread once the file has stayed unchanged for [`QUIET`]
/// (newer bytes for the same file replace these).
pub fn write_later(path: PathBuf, bytes: Vec<u8>) {
    if cfg!(target_family = "wasm") {
        if let Err(e) = write_now(&path, &bytes) {
            tracing::warn!("could not save {}: {e}", path.display());
        }
        return;
    }
    let w = writer();
    w.lock().files.insert(path, (bytes, Instant::now()));
    w.wake.notify_all();
}

/// Writes every file waiting now, and waits for the ones being written.
pub fn flush() {
    if cfg!(target_family = "wasm") {
        return;
    }
    let w = writer();
    // Older bytes being written now land first; then the newest, taken under the same lock
    let mut p = w.lock();
    while p.writing > 0 {
        p = w.done.wait(p).unwrap_or_else(|e| e.into_inner());
    }
    let waiting: Vec<(PathBuf, Vec<u8>)> = p.files.drain().map(|(k, (b, _))| (k, b)).collect();
    drop(p);
    for (path, bytes) in &waiting {
        if let Err(e) = write_now(path, bytes) {
            tracing::warn!("could not save {}: {e}", path.display());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn many_changes_are_one_write_of_the_newest_bytes() {
        let dir = std::env::temp_dir().join(format!("dspk-writer-{}", std::process::id()));
        let path = dir.join("settings.toml");
        for i in 0..20 {
            write_later(path.clone(), format!("width = {i}").into_bytes());
        }
        assert!(!path.exists(), "nothing written while it keeps changing");
        flush();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "width = 19");
        write_later(path.clone(), b"width = 20".to_vec());
        std::thread::sleep(QUIET * 3);
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "width = 20", "written once quiet");
        let _ = std::fs::remove_dir_all(dir);
    }
}
