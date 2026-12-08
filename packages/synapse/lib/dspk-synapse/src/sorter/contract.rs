//! The contract between synapse and a sorter crate: what a sorter says about itself
//! ([`SorterInfo`]: name, licence, parameters as a JSON Schema with their defaults) and how it is
//! run ([`Sorter::run`]: a recording and its probe in, parameters as JSON, a sorting out). The
//! sorter programs (`tools/`), `dspk sort` and the app drive every sorter through it; each sorter
//! crate implements it once per sorter.

use cubecl::prelude::Client;
use dspk_ops::base::{DspError, DspResult, ProgressSink, RecordingSource};
use schemars::JsonSchema;
use serde::Serialize;
use serde::de::DeserializeOwned;

use crate::probe::SensorLayout;
use crate::types::SortingOutput;

/// What a sorter says about itself (the protocol's `describe`).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SorterInfo {
    /// Its name in commands and files (`kilosort4`).
    pub name: &'static str,
    /// Its name for people (`Kilosort4`).
    pub title: &'static str,
    /// One line on what it is.
    pub about: &'static str,
    /// Where to read about it (the paper's DOI link, or the project's page); empty: none.
    pub citation: &'static str,
    pub version: &'static str,
    /// SPDX licence of the code that runs it.
    pub license: &'static str,
    /// Whether it needs a GPU (every dspk sorter also runs on the CPU runtime).
    pub needs_gpu: bool,
    /// The parameters' JSON Schema.
    pub parameters: serde_json::Value,
    /// Every parameter's default, as JSON (what `run` uses for a missing one).
    pub defaults: serde_json::Value,
    /// Files given beside the parameters, `(name, help)` (a string field of the parameter object:
    /// Kilosort's `templates`).
    pub files: &'static [(&'static str, &'static str)],
    /// The data it wants: the raw recording when it filters, re-references and whitens itself
    /// (every dspk sorter today), else the processed recording (a view's pipeline output).
    pub input: SorterInput,
}

/// The recording a sorter reads (the protocol's `describe` writes it as `"raw"` / `"processed"`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum SorterInput {
    /// The recording as stored: the sorter preprocesses it itself.
    Raw,
    /// The output of the view's processing (filtered, re-referenced …).
    Processed,
}

/// A sorter, as synapse drives it.
pub trait Sorter: Send + Sync {
    fn info(&self) -> SorterInfo;

    /// Sorts `source` (probe `probe`) on `client`'s device with `params` (an object; missing
    /// fields take their defaults), reporting progress to `progress`.
    ///
    /// # Errors
    ///
    /// When `params` does not match the schema, or the sort fails.
    fn run(
        &self,
        client: &Client,
        source: &dyn RecordingSource,
        probe: &SensorLayout,
        params: &serde_json::Value,
        progress: &dyn ProgressSink,
    ) -> DspResult<SortingOutput>;
}

/// A config's JSON Schema and its defaults as JSON (for [`SorterInfo`]).
pub fn describe_config<C: JsonSchema + Serialize + Default>() -> (serde_json::Value, serde_json::Value) {
    let schema = serde_json::to_value(schemars::schema_for!(C)).unwrap_or(serde_json::Value::Null);
    let defaults = serde_json::to_value(C::default()).unwrap_or(serde_json::Value::Null);
    (schema, defaults)
}

/// `params` read as config `C` (fields missing from `params` take `C`'s defaults: `C` is
/// `#[serde(default)]`).
///
/// # Errors
///
/// [`DspError::InvalidConfig`] when `params` does not match `C`.
pub fn read_config<C: DeserializeOwned>(params: &serde_json::Value) -> DspResult<C> {
    let params = if params.is_null() { serde_json::json!({}) } else { params.clone() };
    serde_json::from_value(params).map_err(|e| DspError::InvalidConfig(format!("sorter parameters: {e}")))
}
