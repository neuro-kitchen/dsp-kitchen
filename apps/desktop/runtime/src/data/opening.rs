//! What one **Open…** opens, from what was picked: the same rules on a computer (the system's
//! file chooser, real paths) and in a page on its own (the browser's folder chooser, the files in
//! it). A file inside a `.zarr` opens that recording, a `.meta` its `.bin`, a project file its
//! recording; a folder holding a project opens the project's recording.

use std::path::{Path, PathBuf};

/// The recording `picked` stands for: the outermost `.zarr` folder it is inside (a file picked
/// in `rec.nwb.zarr/acquisition/…`, or the folder itself), a `.meta`'s `.bin` beside it, else
/// `picked` itself (a `.bin`, a `.wav`, a project file: the store resolves those).
pub fn recording_of(picked: &Path) -> PathBuf {
    if let Some(zarr) = picked.ancestors().filter(|a| is_zarr(a)).last() {
        return zarr.to_path_buf();
    }
    if picked.extension().is_some_and(|e| e.eq_ignore_ascii_case("meta")) {
        let bin = picked.with_extension("bin");
        if bin.exists() {
            return bin;
        }
    }
    picked.to_path_buf()
}

fn is_zarr(p: &Path) -> bool {
    p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.to_ascii_lowercase().ends_with(".zarr"))
}

/// The recording a project file (`project_json`, its text) opens among `recordings` (paths
/// relative to the project's folder): the newest converted recording it lists (kind
/// `recording`), else its first data file that is one of `recordings`. `None` when the text is
/// not a project file or names none of them.
pub fn project_choice(project_json: &str, recordings: &[String]) -> Option<String> {
    let doc: serde_json::Value = serde_json::from_str(project_json).ok()?;
    let listed = |p: &str| recordings.iter().find(|r| r.trim_end_matches('/') == p.trim_end_matches('/')).cloned();
    let converted = doc["results"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|r| r["kind"] == "recording")
        .filter_map(|r| Some((r["created_unix"].as_u64().unwrap_or(0), listed(r["path"].as_str()?)?)))
        .max_by_key(|(t, _)| *t)
        .map(|(_, p)| p);
    converted.or_else(|| doc["data"].as_array().into_iter().flatten().find_map(|d| listed(d["path"].as_str()?)))
}

/// The name a project file has in a folder picked in a page: `project.<app>.json` (dspk's
/// `project.dspk.json`), at the folder's top.
pub fn is_project_file(relative: &str) -> bool {
    !relative.contains('/') && relative.starts_with("project.") && relative.ends_with(".json")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_file_inside_a_zarr_opens_the_zarr() {
        let p = Path::new("/d/rec.nwb.zarr/acquisition/raw/data/zarr.json");
        assert_eq!(recording_of(p), Path::new("/d/rec.nwb.zarr"));
        assert_eq!(recording_of(Path::new("/d/rec.zarr")), Path::new("/d/rec.zarr"));
        assert_eq!(recording_of(Path::new("/d/rec.bin")), Path::new("/d/rec.bin"));
        assert_eq!(recording_of(Path::new("/d/project.dspk.json")), Path::new("/d/project.dspk.json"));
    }

    #[test]
    fn a_meta_opens_its_bin() {
        let dir = std::env::temp_dir().join(format!("dspk-opening-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("a.bin"), b"").unwrap();
        assert_eq!(recording_of(&dir.join("a.meta")), dir.join("a.bin"));
        assert_eq!(recording_of(&dir.join("b.meta")), dir.join("b.meta"), "no .bin: as picked");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_project_opens_its_converted_recording_else_its_data() {
        let recordings = vec!["a.bin".to_string(), "a.nwb.zarr".to_string(), "b.wav".to_string()];
        let project = r#"{"kitchen_project":1,"data":[{"path":"a.bin"}],"results":[
            {"path":"a.dspk.zarr","kind":"derived","created_unix":9},
            {"path":"old.nwb.zarr","kind":"recording","created_unix":8},
            {"path":"a.nwb.zarr","kind":"recording","created_unix":5}]}"#;
        assert_eq!(project_choice(project, &recordings).as_deref(), Some("a.nwb.zarr"), "the newest one present");
        let plain = r#"{"data":[{"path":"gone.bin"},{"path":"a.bin"}]}"#;
        assert_eq!(project_choice(plain, &recordings).as_deref(), Some("a.bin"));
        assert_eq!(project_choice("not json", &recordings), None);
        assert!(is_project_file("project.dspk.json") && !is_project_file("x/project.dspk.json"));
    }
}
