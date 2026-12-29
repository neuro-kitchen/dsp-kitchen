//! What a run is asked to do, as plain data: made by an interface, launched by [`super::launch()`].
//! What the computer that runs it decides (which program, which compute runtime) is the
//! [`super::Launcher`]'s, never the request's.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

/// Probe presets of `--probe` (`None`: the geometry the recording carries).
pub const PROBES: [(Option<&str>, &str); 7] = [
    (None, "From the recording"),
    (Some("neuropixels1"), "Neuropixels 1.0"),
    (Some("neuropixels2"), "Neuropixels 2.0"),
    (Some("tetrode"), "Tetrode"),
    (Some("utah"), "Utah array"),
    (Some("hdemg4x8"), "HD-EMG 4×8"),
    (Some("hdemg8x8"), "HD-EMG 8×8"),
];

/// What a sorter reads of the recording.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SortInput {
    /// The recording as stored: the sorter filters and whitens it itself.
    #[default]
    Raw,
    /// The recording with its processing applied, already written to this file.
    Processed(PathBuf),
}

/// A sorter parameter set away from its default.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Parameter {
    /// The flag's name, without its dashes (`th-learned`).
    pub flag: String,
    /// The value as text; several values are separated by commas.
    pub value: String,
}

impl Parameter {
    /// `flag` with or without its dashes (`--th-learned`, as a sorter program describes it).
    pub fn new(flag: &str, value: impl Into<String>) -> Self {
        Self { flag: flag.trim_start_matches('-').to_string(), value: value.into() }
    }
}

/// A whole run of a sorter.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SortRequest {
    /// The sorter's name (`kilosort4`), one of [`super::describe::SORTERS`].
    pub sorter: String,
    /// The recording, as the interface opened it: a file, a folder, or `dspk://<server>/<path>`.
    pub recording: PathBuf,
    /// The source inside the recording; none: the program picks the largest electrical one.
    pub source: Option<String>,
    /// Whether the sorter reads the recording as stored or its processed copy.
    pub input: SortInput,
    /// Where the part to sort starts, in seconds; none: at the recording's start.
    pub start_sec: Option<f64>,
    /// How long the part to sort is, in seconds; none: to the recording's end.
    pub duration_sec: Option<f64>,
    /// The probe preset, one of [`PROBES`]; none: the geometry the recording carries.
    pub probe: Option<String>,
    /// The parameters changed from the sorter's defaults, in the order they are passed.
    pub parameters: Vec<Parameter>,
    /// The sorting to write (`<name>.sorting.zarr`).
    pub output: PathBuf,
}

impl SortRequest {
    /// The file the sorter reads, and the source inside it (a processed copy has only one).
    pub fn reads(&self) -> (&Path, Option<&str>) {
        match &self.input {
            SortInput::Raw => (&self.recording, self.source.as_deref()),
            SortInput::Processed(written) => (written, None),
        }
    }

    /// The probe as people read it (`Neuropixels 1.0`).
    pub fn probe_label(&self) -> &str {
        let probe = self.probe.as_deref();
        PROBES.iter().find(|(p, _)| *p == probe).map_or(probe.unwrap_or_default(), |(_, label)| *label)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_sort_request_goes_through_json() {
        let whole = SortRequest {
            sorter: "kilosort4".into(),
            recording: "/d/rec.bin".into(),
            source: Some("imec0.ap".into()),
            input: SortInput::Raw,
            start_sec: Some(10.0),
            duration_sec: None,
            probe: Some("neuropixels1".into()),
            parameters: vec![Parameter::new("--th-learned", "8")],
            output: "/d/results/rec.kilosort4.sorting.zarr".into(),
        };
        let v = serde_json::to_value(&whole).unwrap();
        assert_eq!(v["input"], "raw");
        assert_eq!(v["parameters"][0], serde_json::json!({"flag": "th-learned", "value": "8"}));
        assert_eq!(serde_json::from_value::<SortRequest>(v).unwrap(), whole);
        let processed = SortRequest {
            input: SortInput::Processed("/d/results/rec.v1.processed.zarr".into()),
            probe: None,
            ..whole.clone()
        };
        let text = serde_json::to_string(&processed).unwrap();
        assert_eq!(serde_json::from_str::<SortRequest>(&text).unwrap(), processed);
        assert_eq!(processed.reads(), (Path::new("/d/results/rec.v1.processed.zarr"), None));
        assert_eq!(whole.reads(), (Path::new("/d/rec.bin"), Some("imec0.ap")));
        assert_eq!((whole.probe_label(), processed.probe_label()), ("Neuropixels 1.0", "From the recording"));
    }
}
