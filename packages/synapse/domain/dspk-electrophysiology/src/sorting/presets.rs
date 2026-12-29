//! Named sets of a sorter's changed parameters, `<root>/<sorter>/<name>.json`
//! (`{"sorter", "name", "parameters": {name: value}}`), saved from Sort's Parameters tab and
//! picked there again. Two roots: the project's (`.dspk/presets/`, where presets are saved) and
//! the user's library (`<config>/dspk-app/sorter-presets/`); the project's comes first, and a
//! library preset used is copied into the project.

use std::path::{Path, PathBuf};

use serde_json::{Map, Value, json};

/// The folder of `sorter`'s presets under `root` (the app's settings folder).
fn folder(root: &Path, sorter: &str) -> PathBuf {
    root.join(file_name(sorter))
}

/// `name` as a file name: letters, digits, `-`, `_`, `.` and spaces kept, the rest `_`.
fn file_name(name: &str) -> String {
    name.trim().chars().map(|c| if c.is_alphanumeric() || "-_. ".contains(c) { c } else { '_' }).collect()
}

/// The user's library of presets (every project).
pub fn library() -> Option<PathBuf> {
    Some(dspk_session::paths::app_config_dir()?.join("sorter-presets"))
}

/// Where presets are looked up for `recording`: its project's, then the library.
pub fn roots(recording: Option<&Path>) -> Vec<PathBuf> {
    recording.map(|r| super::names::project(r).presets_dir()).into_iter().chain(library()).collect()
}

/// The names in every root (the first root's first), without repeats.
pub fn list_all(roots: &[PathBuf], sorter: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for r in roots {
        for n in list(r, sorter) {
            if !out.contains(&n) {
                out.push(n);
            }
        }
    }
    out
}

/// Preset `name` from the first root that has it; one from a later root (the library) is copied
/// into the first (the project's).
pub fn read_first(roots: &[PathBuf], sorter: &str, name: &str) -> Option<Vec<(String, String)>> {
    let at = roots.iter().position(|r| read(r, sorter, name).is_some())?;
    if at > 0 {
        let item = folder(&roots[at], sorter).join(format!("{}.json", file_name(name)));
        let _ = kitchen_services::project::ProjectLayout::take_from_library(&item, &folder(&roots[0], sorter));
    }
    read(&roots[at], sorter, name)
}

/// `sorter`'s preset names, sorted.
pub fn list(root: &Path, sorter: &str) -> Vec<String> {
    let mut out: Vec<String> = std::fs::read_dir(folder(root, sorter))
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| {
            let p = e.path();
            if p.extension()? != "json" {
                return None;
            }
            Some(p.file_stem()?.to_string_lossy().into_owned())
        })
        .collect();
    out.sort_by_key(|n| n.to_lowercase());
    out
}

/// Saves `parameters` (name, value) as `sorter`'s preset `name`, replacing one of that name.
pub fn save(root: &Path, sorter: &str, name: &str, parameters: &[(String, String)]) -> std::io::Result<PathBuf> {
    let name = file_name(name);
    if name.is_empty() {
        return Err(std::io::Error::other("a preset needs a name"));
    }
    let dir = folder(root, sorter);
    std::fs::create_dir_all(&dir)?;
    let params: Map<String, Value> = parameters.iter().map(|(n, v)| (n.clone(), Value::String(v.clone()))).collect();
    let text = serde_json::to_string_pretty(&json!({ "sorter": sorter, "name": name, "parameters": params }))
        .map_err(std::io::Error::other)?;
    let path = dir.join(format!("{name}.json"));
    std::fs::write(&path, text + "\n")?;
    Ok(path)
}

/// `sorter`'s preset `name`: its parameters (name, value).
pub fn read(root: &Path, sorter: &str, name: &str) -> Option<Vec<(String, String)>> {
    let text = std::fs::read_to_string(folder(root, sorter).join(format!("{}.json", file_name(name)))).ok()?;
    let v: Value = serde_json::from_str(&text).ok()?;
    Some(
        v["parameters"]
            .as_object()?
            .iter()
            .map(|(k, v)| (k.clone(), v.as_str().map_or_else(|| v.to_string(), str::to_string)))
            .collect(),
    )
}

/// Deletes `sorter`'s preset `name`.
pub fn delete(root: &Path, sorter: &str, name: &str) -> std::io::Result<()> {
    std::fs::remove_file(folder(root, sorter).join(format!("{}.json", file_name(name))))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn presets_are_saved_listed_read_and_deleted() {
        let root = std::env::temp_dir().join(format!("dspk-presets-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let p = vec![("th_learned".to_string(), "8".to_string()), ("nblocks".to_string(), "0".to_string())];
        save(&root, "kilosort4", "Tetrode no drift", &p).unwrap();
        save(&root, "kilosort4", "a/b", &p[..1]).unwrap();
        assert_eq!(list(&root, "kilosort4"), ["a_b", "Tetrode no drift"]);
        let mut back = read(&root, "kilosort4", "Tetrode no drift").unwrap();
        back.sort();
        assert_eq!(back, [("nblocks".to_string(), "0".to_string()), ("th_learned".to_string(), "8".to_string())]);
        assert!(list(&root, "mountainsort5").is_empty());
        delete(&root, "kilosort4", "a/b").unwrap();
        assert_eq!(list(&root, "kilosort4"), ["Tetrode no drift"]);
        assert!(save(&root, "kilosort4", "  ", &p).is_err());
        // The project's first; a library preset used is copied into the project
        let project = root.join("project");
        save(&project, "kilosort4", "mine", &p).unwrap();
        let roots = [project.clone(), root.clone()];
        assert_eq!(list_all(&roots, "kilosort4"), ["mine", "Tetrode no drift"]);
        assert!(read_first(&roots, "kilosort4", "Tetrode no drift").is_some());
        assert_eq!(list(&project, "kilosort4"), ["mine", "Tetrode no drift"]);
        let _ = std::fs::remove_dir_all(&root);
    }
}
