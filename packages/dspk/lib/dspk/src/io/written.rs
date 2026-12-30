//! When a recording was last written: what is kept of it (an open one, its overview, its tiles) is
//! old once that changes.

use std::path::{Path, PathBuf};
use std::time::SystemTime;

/// Appended to a pipeline's output for the steps that made it, written beside it once it is whole.
pub const PROVENANCE_SUFFIX: &str = ".pipeline.json";

/// The file beside `output` with the steps that made it.
pub fn provenance_path(output: &Path) -> PathBuf {
    let mut name = output.file_name().unwrap_or_default().to_os_string();
    name.push(PROVENANCE_SUFFIX);
    output.with_file_name(name)
}

/// When the recording at `path` was last written; `None`: it is not there.
///
/// A store written again in its place keeps its folder's time. Its `zarr.json` is written first, and
/// its steps ([`provenance_path`]) last: what was read of it in between is old after that too.
pub fn written_at(path: &Path) -> Option<SystemTime> {
    let at = |path: &Path| std::fs::metadata(path).and_then(|meta| meta.modified()).ok();
    let own = at(path)?;
    if !path.is_dir() {
        return Some(own);
    }
    [at(&path.join("zarr.json")), at(&provenance_path(path))].into_iter().flatten().max().or(Some(own))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn a_store_written_again_in_its_place_is_newer() {
        let dir = std::env::temp_dir().join(format!("dspk_io_written_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let store = dir.join("a.zarr");
        assert_eq!(written_at(&store), None);
        std::fs::create_dir_all(store.join("traces")).unwrap();
        assert!(written_at(&store).is_some(), "a folder with no `zarr.json`: its own time");
        let write = |file: &Path, seconds: u64| {
            let time = SystemTime::UNIX_EPOCH + Duration::from_secs(seconds);
            std::fs::write(file, "{}").unwrap();
            std::fs::File::options().write(true).open(file).unwrap().set_modified(time).unwrap();
            time
        };
        // Files that come and go beside the data (a cache) do not make it another recording
        let first = write(&store.join("zarr.json"), 100);
        assert_eq!(written_at(&store), Some(first));
        // Being written again, then whole
        let begun = write(&store.join("zarr.json"), 200);
        assert_eq!(written_at(&store), Some(begun));
        let whole = write(&provenance_path(&store), 300);
        assert_eq!(written_at(&store), Some(whole));
        assert_eq!(provenance_path(&store), dir.join("a.zarr.pipeline.json"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
