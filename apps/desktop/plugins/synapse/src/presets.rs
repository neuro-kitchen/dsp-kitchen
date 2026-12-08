//! Named sets of a sorter's changed parameters: `<config>/dspk-app/sorter-presets/<sorter>/<name>.json`
//! (`{"sorter", "name", "parameters": {name: value}}`), saved from Sort's Parameters tab and
//! picked there again.

use std::path::{Path, PathBuf};

use serde_json::{Map, Value, json};

/// The folder of `sorter`'s presets under `root` (the app's settings folder).
fn folder(root: &Path, sorter: &str) -> PathBuf {
    root.join("sorter-presets").join(file_name(sorter))
}

/// `name` as a file name: letters, digits, `-`, `_`, `.` and spaces kept, the rest `_`.
fn file_name(name: &str) -> String {
    name.trim().chars().map(|c| if c.is_alphanumeric() || "-_. ".contains(c) { c } else { '_' }).collect()
}

/// The app's settings folder.
pub fn root() -> Option<PathBuf> {
    dspk_session::paths::app_config_dir()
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
        let _ = std::fs::remove_dir_all(&root);
    }
}
