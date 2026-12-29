//! Zarr v3 groups and arrays (`zarrs`), shared by every Zarr-based format: in a folder on disk,
//! or read from any store (`*_in`: the files a browser page picked, held in memory).
//!
//! Writes arrays with `_DTYPE` and `_ARRAY_DIMENSIONS` attributes (the hdmf-zarr convention). In a
//! browser page there is no file system: [`open_store`] (and what opens folders through it) says
//! so.

use std::path::Path;
use std::sync::Arc;

use dspk_ops::base::{DspError, DspResult};
use serde_json::{Map, Value, json};
use zarrs::array::{Array, ArrayBuilder, DataType, data_type};
use zarrs::group::GroupBuilder;
use zarrs::storage::{ReadableStorageTraits, ReadableWritableListableStorage};

use crate::io::container::npy::{NpyArray, NpyElement};

fn zarr_err(path: &Path, context: &str, err: impl std::fmt::Display) -> DspError {
    DspError::Io(format!("zarr {} ({context}): {err}", path.display()))
}

/// Opens the Zarr v3 filesystem store at `dir`.
#[cfg(not(target_family = "wasm"))]
pub fn open_store(dir: &Path) -> DspResult<ReadableWritableListableStorage> {
    let store = zarrs::filesystem::FilesystemStore::new(dir).map_err(|e| zarr_err(dir, "open store", e))?;
    Ok(Arc::new(store))
}

/// A browser page has no file system: folders are read from the files it picked ([`read_array_in`]).
#[cfg(target_family = "wasm")]
pub fn open_store(dir: &Path) -> DspResult<ReadableWritableListableStorage> {
    Err(zarr_err(dir, "open store", "a browser page has no file system"))
}

/// Opens a read-write Zarr v3 filesystem store at `dir`, creating directories if needed.
pub fn open_rw_store(dir: &Path) -> DspResult<ReadableWritableListableStorage> {
    std::fs::create_dir_all(dir).map_err(|e| zarr_err(dir, "mkdir", e))?;
    open_store(dir)
}

/// Every element of the array at `path` in `store`; `None` when it is missing or unreadable as `T`.
pub fn read_all<T: zarrs::array::ElementOwned>(store: &Arc<dyn ReadableStorageTraits>, path: &str) -> Option<Vec<T>> {
    let a = Array::open(store.clone(), path).ok()?;
    a.retrieve_array_subset::<Vec<T>>(&a.subset_all()).ok()
}

/// Writes a Zarr v3 group at `node_path` (e.g. `"/"`, `"/units"`, `"/spikes"`) with `attributes`.
pub fn write_group(
    store: &ReadableWritableListableStorage,
    dir: &Path,
    node_path: &str,
    attributes: Map<String, Value>,
) -> DspResult<()> {
    let mut group = GroupBuilder::new().build(store.clone(), node_path).map_err(|e| zarr_err(dir, node_path, e))?;
    *group.attributes_mut() = attributes;
    group.store_metadata().map_err(|e| zarr_err(dir, node_path, e))
}

/// Reads the `zarr.json` document of `node_path` (e.g. `""` or `"/units/spike_times"`).
pub fn read_node_json(dir: &Path, node_path: &str) -> Option<Value> {
    let rel = node_path.trim_start_matches('/');
    let json_path = if rel.is_empty() { dir.join("zarr.json") } else { dir.join(rel).join("zarr.json") };
    let text = std::fs::read_to_string(json_path).ok()?;
    serde_json::from_str(&text).ok()
}

/// Reads the `attributes` object from `<node_path>/zarr.json`.
pub fn read_node_attributes(dir: &Path, node_path: &str) -> Option<Map<String, Value>> {
    read_node_json(dir, node_path)?.get("attributes")?.as_object().cloned()
}

/// Returns `true` if `node_path` exists in `dir` (`<node>/zarr.json`).
pub fn has_array(dir: &Path, node_path: &str) -> bool {
    let rel = node_path.trim_start_matches('/');
    dir.join(rel).join("zarr.json").is_file()
}

#[allow(clippy::too_many_arguments)]
fn build_and_store<T: zarrs::array::Element + Copy>(
    store: &ReadableWritableListableStorage,
    dir: &Path,
    node_path: &str,
    shape: &[usize],
    dtype: DataType,
    fill: zarrs::array::FillValue,
    dtype_attr: &str,
    dims: &[&str],
    mut attrs: Map<String, Value>,
    data: &[T],
) -> DspResult<()> {
    let expected: usize = shape.iter().product();
    if expected != data.len() {
        return Err(DspError::InvalidConfig(format!(
            "{}:{node_path}: {} values do not match shape {shape:?}",
            dir.display(),
            data.len()
        )));
    }
    attrs.insert("_DTYPE".into(), json!(dtype_attr));
    if !dims.is_empty() {
        attrs.insert("_ARRAY_DIMENSIONS".into(), json!(dims));
    }
    let z_shape: Vec<u64> = shape.iter().map(|&s| s as u64).collect();
    let z_chunks: Vec<u64> = shape.iter().map(|&s| (s as u64).max(1)).collect();
    let mut builder = ArrayBuilder::new(z_shape, z_chunks, dtype, fill);
    builder.attributes(attrs);
    if !dims.is_empty() {
        builder.dimension_names(dims.iter().copied().map(Some).collect::<Vec<_>>().into());
    }
    let array = builder.build(store.clone(), node_path).map_err(|e| zarr_err(dir, node_path, e))?;
    array.store_metadata().map_err(|e| zarr_err(dir, node_path, e))?;
    if !data.is_empty() {
        array.store_array_subset(&array.subset_all(), data).map_err(|e| zarr_err(dir, node_path, e))?;
    }
    Ok(())
}

macro_rules! write_array {
    ($($name:ident: $t:ty, $data_type:ident, $dtype:literal;)*) => {$(
        #[doc = concat!("Writes `data` (C order) as a `", $dtype, "` array at `node_path`, in one chunk.")]
        pub fn $name(
            store: &ReadableWritableListableStorage,
            dir: &Path,
            node_path: &str,
            data: &[$t],
            shape: &[usize],
            dims: &[&str],
            attrs: Map<String, Value>,
        ) -> DspResult<()> {
            let fill = zarrs::array::FillValue::from(<$t>::default());
            build_and_store(store, dir, node_path, shape, data_type::$data_type(), fill, $dtype, dims, attrs, data)
        }
    )*};
}
write_array! {
    write_array_u64: u64, uint64, "uint64";
    write_array_i64: i64, int64, "int64";
    write_array_i32: i32, int32, "int32";
    write_array_f32: f32, float32, "float32";
    write_array_f64: f64, float64, "float64";
}

/// Writes strings (`data_type` `string`, variable-length UTF-8): NWB's text fields. `shape` `[]`
/// is a scalar (one value).
pub fn write_array_str(
    store: &ReadableWritableListableStorage,
    dir: &Path,
    node_path: &str,
    data: &[&str],
    shape: &[usize],
    attrs: Map<String, Value>,
) -> DspResult<()> {
    build_and_store(
        store,
        dir,
        node_path,
        shape,
        data_type::string(),
        zarrs::array::FillValue::from(""),
        "str",
        &[],
        attrs,
        data,
    )
}

/// Reads a Zarr v3 array at `node_path`, converting elements to `T`.
pub fn read_array<T: NpyElement>(dir: &Path, node_path: &str) -> DspResult<NpyArray<T>> {
    if !has_array(dir, node_path) {
        return Err(DspError::UnsupportedFormat(format!("{}: no Zarr array '{node_path}'", dir.display())));
    }
    let store: Arc<dyn ReadableStorageTraits> = open_store(dir)?;
    read_array_in(&store, dir, node_path)
}

/// The `zarr.json` document of `node_path` in `store`.
pub fn read_node_json_in(store: &Arc<dyn ReadableStorageTraits>, node_path: &str) -> Option<Value> {
    let rel = node_path.trim_matches('/');
    let key = if rel.is_empty() { "zarr.json".to_string() } else { format!("{rel}/zarr.json") };
    let bytes = store.get(&zarrs::storage::StoreKey::new(key).ok()?).ok()??;
    serde_json::from_slice(&bytes).ok()
}

/// Whether `store` holds an array at `node_path`.
pub fn has_array_in(store: &Arc<dyn ReadableStorageTraits>, node_path: &str) -> bool {
    read_node_json_in(store, node_path).is_some_and(|m| m.get("node_type").and_then(Value::as_str) == Some("array"))
}

/// The array at `node_path` of `store` (named `label` in errors), converted to `T`.
pub fn read_array_in<T: NpyElement>(
    store: &Arc<dyn ReadableStorageTraits>,
    label: &Path,
    node_path: &str,
) -> DspResult<NpyArray<T>> {
    let meta = read_node_json_in(store, node_path)
        .ok_or_else(|| DspError::UnsupportedFormat(format!("{}:{node_path}: invalid zarr.json", label.display())))?;
    let dtype = meta.get("data_type").and_then(Value::as_str).unwrap_or("float32");
    let z_path = if node_path.starts_with('/') { node_path.to_string() } else { format!("/{node_path}") };
    let array = Array::open(store.clone(), &z_path).map_err(|e| zarr_err(label, &z_path, e))?;
    let shape: Vec<usize> = array.shape().iter().map(|&d| d as usize).collect();
    if shape.iter().product::<usize>() == 0 {
        return Ok(NpyArray { data: Vec::new(), shape });
    }
    macro_rules! read {
        ($t:ty, $to:ident, $as:ty) => {
            array
                .retrieve_array_subset::<Vec<$t>>(&array.subset_all())
                .map_err(|e| zarr_err(label, &z_path, e))?
                .into_iter()
                .map(|v| T::$to(v as $as))
                .collect()
        };
    }
    let data: Vec<T> = match dtype {
        "uint8" | "bool" => read!(u8, from_u64, u64),
        "uint16" => read!(u16, from_u64, u64),
        "uint32" => read!(u32, from_u64, u64),
        "uint64" => read!(u64, from_u64, u64),
        "int8" => read!(i8, from_i64, i64),
        "int16" => read!(i16, from_i64, i64),
        "int32" => read!(i32, from_i64, i64),
        "int64" => read!(i64, from_i64, i64),
        "float32" => read!(f32, from_f64, f64),
        "float64" => read!(f64, from_f64, f64),
        other => {
            return Err(DspError::UnsupportedFormat(format!(
                "{}:{z_path}: unsupported Zarr data_type '{other}'",
                label.display()
            )));
        }
    };
    Ok(NpyArray { data, shape })
}

#[cfg(all(test, not(target_family = "wasm")))]
mod tests {
    use super::*;

    #[test]
    fn a_missing_array_is_named_in_the_error() {
        let dir = std::env::temp_dir().join(format!("dspk_zarr_missing_{}", std::process::id()));
        let store = open_rw_store(&dir).unwrap();
        write_array_i32(&store, &dir, "/a", &[1, -2], &[2], &["n"], Map::new()).unwrap();
        assert_eq!(read_array::<f32>(&dir, "/a").unwrap().data, vec![1.0, -2.0]);
        assert!(!has_array(&dir, "/b"));
        assert!(read_array::<f32>(&dir, "/b").unwrap_err().to_string().contains("no Zarr array '/b'"));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
