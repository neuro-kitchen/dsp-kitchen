//! The calls that read an open curation (`app.call`), described with their JSON Schemas so that an
//! agent can make them too. They name the document, by its id or its path, instead of sending a list
//! of edits as [`super::service`]'s do, and units by their ids, in the question and in the answer: an
//! id stays a unit's own while others edit, a position does not.
//!
//! None of them changes anything: edits go through `doc.apply` ([`super::document`]).

use std::path::{Path, PathBuf};
use std::sync::Arc;

use dspk_ops::base::RecordingSource;
use dspk_synapse::curation::{SortingData, merged_parts, similar, split};
use kitchen_client::{Method, Reply, RuntimeError};
use schemars::JsonSchema;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::channel::{ChannelRequest, ChannelUnits, MAX_SPIKES_PER_UNIT, MAX_UNITS, channel_units};
use super::document::{failed, schema_of};
use super::open::{Curated, Curations, OpenCuration};
use super::service::{SortingFiles, UnitRow, files_of, units_of};
use super::views::{
    FEATURE_GRID_CHANNELS, FeatureBasis, PlotSettings, SIGNAL_VIEWS, SPIKES_PER_UNIT, ViewKind, ViewsRequest,
    from_signal,
};

/// The most rows one `curation.units` answers.
pub const MAX_ROWS: usize = 1000;
/// Rows, and similar units, when the caller names no number.
const ROWS: usize = 100;
const SIMILAR: usize = 10;

/// What a program knows that a curation does not.
pub trait Host: Send + Sync {
    /// Where the path a caller names is, checked as the program checks every path of a caller.
    fn resolve(&self, path: &str) -> Reply<PathBuf>;

    /// The sorting that the open document `doc` is the curation of. The runtime gives ids, so only
    /// the program knows; one that cannot tell keeps this, and its callers name the path.
    fn document(&self, doc: &str) -> Reply<PathBuf> {
        Err(RuntimeError::NotFound(format!("no document {doc} here: name the sorting by its `path` (see `docs`)")))
    }

    /// The recording the sorting in the folder `sorting` was made from, read through `processing`
    /// (pipeline nodes in JSON, in order; none: as stored).
    fn recording(&self, sorting: &Path, processing: &[String]) -> Reply<Arc<dyn RecordingSource>>;

    /// The recording a caller names (`path`, and `source` of its signals, `""` its default), read as
    /// [`Self::recording`] reads one.
    fn named_recording(&self, path: &str, source: &str, processing: &[String]) -> Reply<Arc<dyn RecordingSource>> {
        let _ = (source, processing);
        Err(RuntimeError::Unsupported(format!("{path}: here a sorting's own recording is read; leave `recording` out")))
    }
}

/// The recording a call reads: the one it names, else the sorting's.
fn read_from(
    host: &dyn Host,
    sorting: &Path,
    (recording, source): (&Option<String>, &Option<String>),
    processing: &[String],
) -> Reply<Arc<dyn RecordingSource>> {
    match recording {
        Some(path) => host.named_recording(path, source.as_deref().unwrap_or_default(), processing),
        None => host.recording(sorting, processing),
    }
}

/// `curation.units`: rows of the unit table.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct UnitsAsk {
    /// The column to sort by: unit, label, spikes, rate, snr, isi, presence, amp_cut or score.
    #[serde(default = "by_unit")]
    column: String,
    #[serde(default)]
    descending: bool,
    /// Only the units labelled so.
    #[serde(default)]
    label: Option<String>,
    /// Rows left out from the start.
    #[serde(default)]
    offset: usize,
    /// Rows answered, at most 1000.
    #[serde(default = "rows")]
    limit: usize,
}

fn by_unit() -> String {
    "unit".into()
}

fn rows() -> usize {
    ROWS
}

fn spikes_per_unit() -> usize {
    SPIKES_PER_UNIT
}

/// The answer to `curation.units`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct UnitsPage {
    /// Every label in use (the filter's choices).
    pub labels: Vec<String>,
    /// Units in the sorting, whatever their label.
    pub total: usize,
    /// Units the label filter keeps: the rows there are to page through.
    pub kept: usize,
    /// The rows asked for. A number that is not known (SNR and score after a merge) is null.
    pub units: Vec<UnitRow>,
}

/// `curation.unit`: one unit.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct UnitAsk {
    /// The unit's id.
    unit: usize,
    /// How many similar units to answer (none by 0).
    #[serde(default = "similar_units")]
    similar: usize,
}

fn similar_units() -> usize {
    SIMILAR
}

/// The answer to `curation.unit`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct UnitDetail {
    /// Its row of the unit table.
    pub row: UnitRow,
    /// Its place in the sorting: what the charts of `curation.views` number a unit's colour by.
    pub index: usize,
    /// The channel it is largest on.
    pub channel: usize,
    /// The channels its template has signal on, the largest first.
    pub channels: Vec<usize>,
    /// Where it is on the probe (µm, x and y), when the sorting has the probe.
    pub position: Option<(f32, f32)>,
    /// The units merged into it; `curation` edit `unmerge` brings them back.
    pub merged_from: Vec<usize>,
    /// The units most like it by template, the most alike first. Empty without templates.
    pub similar: Vec<SimilarUnit>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SimilarUnit {
    pub unit: usize,
    /// 1: the same template.
    pub similarity: f32,
}

/// `curation.views`: charts read from the recording.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct ViewsAsk {
    /// The units' ids, the first leads (at most 64).
    units: Vec<usize>,
    /// Which charts: waveforms, features, feature_grid, template_features (two units).
    wanted: Vec<ViewKind>,
    /// Spikes read of each unit, at most 2000.
    #[serde(default = "spikes_per_unit")]
    spikes_per_unit: usize,
    /// The channel read, as the recording read numbers them; the first unit's when left out.
    #[serde(default)]
    channel: Option<usize>,
    /// The channels of feature_grid; the first unit's largest when left out.
    #[serde(default)]
    grid_channels: Option<Vec<usize>>,
    /// Processing applied to the recording first: pipeline nodes in JSON, in order.
    #[serde(default)]
    processing: Vec<String>,
    /// The recording to read, as a path; the one the sorting was made from when left out.
    #[serde(default)]
    recording: Option<String>,
    /// Which of its signals (a file with several); its default when left out.
    #[serde(default)]
    source: Option<String>,
}

/// The answer to `curation.views`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ViewsDrawn {
    /// The charts that could be made: the view and its grid of charts, as data (layers, axes).
    #[schemars(with = "Vec<(ViewKind, Value)>")]
    pub charts: Vec<(ViewKind, super::charts::ChartGrid)>,
    /// How the features were projected: `curation.split` takes it with a lasso drawn on them.
    pub features: Option<FeatureBasis>,
}

/// `curation.channel`: units on one channel.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct ChannelAsk {
    /// The units' ids (at most 64).
    units: Vec<usize>,
    /// The channel read; the first unit's when left out.
    #[serde(default)]
    channel: Option<usize>,
    /// Spikes read of each unit, at most 2000.
    #[serde(default = "spikes_per_unit")]
    spikes_per_unit: usize,
    /// As `curation.views`.
    #[serde(default)]
    processing: Vec<String>,
    /// The recording to read, as a path; the one the sorting was made from when left out.
    #[serde(default)]
    recording: Option<String>,
    /// Which of its signals (a file with several); its default when left out.
    #[serde(default)]
    source: Option<String>,
}

/// `curation.split`: the spikes a lasso holds.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct SplitAsk {
    /// The unit's id.
    unit: usize,
    /// The lasso's corners: (time in s, amplitude), or with `features` (PC1, PC2).
    polygon: Vec<(f32, f32)>,
    /// The projection `curation.views` answered: the lasso is drawn on the features.
    #[serde(default)]
    features: Option<FeatureBasis>,
    /// As `curation.views`: the signal the features were read from.
    #[serde(default)]
    processing: Vec<String>,
    /// The recording to read, as a path; the one the sorting was made from when left out.
    #[serde(default)]
    recording: Option<String>,
    /// Which of its signals (a file with several); its default when left out.
    #[serde(default)]
    source: Option<String>,
}

/// The answer to `curation.split`: what the edit `split` takes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SplitSpikes {
    pub unit: usize,
    /// The sample times of the unit's spikes inside the lasso.
    pub spikes: Vec<u64>,
}

/// `curation.files`: nothing more to say.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct FilesAsk {}

/// `curation.log`: nothing more to say.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct LogAsk {}

/// The schema of `curation.log`'s answer: the curation file
/// ([`dspk_synapse::curation::CurationFile`]).
fn log_file() -> Value {
    let edits = |what: &str| json!({ "type": "array", "items": { "type": "object" }, "description": what });
    json!({
        "type": "object",
        "properties": {
            "dspk_curation": { "type": "integer", "description": "The version of the format." },
            "ops": edits("The edits made, in order, each with who made it and when."),
            "undone": edits("The edits undone that can be put back, the last undone first."),
        },
        "required": ["dspk_curation", "ops"],
    })
}

/// The schema of a call's body: `T`, and the document it is about.
fn takes<T: JsonSchema>() -> Value {
    let mut schema = schema_of::<T>();
    if let Some(schema) = schema.as_object_mut() {
        if let Some(properties) = schema.entry("properties").or_insert_with(|| json!({})).as_object_mut() {
            let text = |what: &str| json!({ "type": "string", "description": what });
            properties.insert("doc".into(), text("The open curation's id. Give this or `path`."));
            properties.insert("path".into(), text("The .sorting.zarr whose curation is open. Give this or `doc`."));
        }
    }
    schema
}

/// The document a call is about.
enum Which {
    Doc(String),
    Path(String),
}

/// Takes the document's name out of a call's body: which one, and the rest of the body.
fn which(body: Value) -> Reply<(Which, Value)> {
    let Value::Object(mut body) = body else {
        return Err(RuntimeError::Invalid("the body is a JSON object with `doc` or `path`".into()));
    };
    let which = match (body.remove("doc"), body.remove("path")) {
        (Some(Value::String(doc)), None) => Which::Doc(doc),
        (None, Some(Value::String(path))) => Which::Path(path),
        _ => {
            return Err(RuntimeError::Invalid(
                "say which curation: `doc` (its id) or `path` (its .sorting.zarr), one of them, as text".into(),
            ));
        }
    };
    Ok((which, Value::Object(body)))
}

fn read<T: DeserializeOwned>(method: &str, body: Value) -> Reply<T> {
    serde_json::from_value(body).map_err(|e| RuntimeError::Invalid(format!("{method}: {e}")))
}

fn answer(value: &impl Serialize) -> Reply<Value> {
    serde_json::to_value(value).map_err(|e| RuntimeError::Io(format!("the answer as JSON: {e}")))
}

impl Curations {
    /// The calls [`Self::call`] answers.
    pub fn methods(&self) -> Vec<Method> {
        let method = |name: &str, summary: &str, takes: Value, gives: Value| Method {
            name: name.into(),
            summary: summary.into(),
            changes: false,
            starts_run: false,
            takes,
            gives,
        };
        vec![
            method(
                "curation.units",
                "The unit table of an open curation as curated now: sorted, filtered by label, a page of rows",
                takes::<UnitsAsk>(),
                schema_of::<UnitsPage>(),
            ),
            method(
                "curation.unit",
                "One unit of an open curation: its numbers, its channels, what was merged into it, similar units",
                takes::<UnitAsk>(),
                schema_of::<UnitDetail>(),
            ),
            method(
                "curation.views",
                "Charts of some units read from the recording (waveforms, features), as data",
                takes::<ViewsAsk>(),
                schema_of::<ViewsDrawn>(),
            ),
            method(
                "curation.channel",
                "Some units on one channel: mean waveform and deviation, and their spikes on two principal components",
                takes::<ChannelAsk>(),
                schema_of::<ChannelUnits>(),
            ),
            method(
                "curation.split",
                "The spikes of a unit inside a lasso, to split off with the edit `split`; changes nothing itself",
                takes::<SplitAsk>(),
                schema_of::<SplitSpikes>(),
            ),
            method(
                "curation.files",
                "The files of an open curation's sorting, and their sizes",
                takes::<FilesAsk>(),
                schema_of::<SortingFiles>(),
            ),
            method(
                "curation.log",
                "The whole log of an open curation, as its file has it: every edit with the spikes a split names. \
                 The document's body (`doc.get`) says the same without the spikes, and is enough to follow the work",
                takes::<LogAsk>(),
                log_file(),
            ),
        ]
    }

    /// Answers the call `method` with `body`. Computes the curated sorting when it is the first to
    /// need it since a change.
    ///
    /// # Errors
    ///
    /// `not_found` for a call, a curation that is not open or a unit that is not there, `invalid`
    /// for a body that is not as the call's schema says.
    pub fn call(&self, method: &str, body: Value, host: &dyn Host) -> Reply<Value> {
        let answers: fn(&Self, &OpenCuration, Value, &dyn Host) -> Reply<Value> = match method {
            "curation.units" => |_, open, body, _| answer(&units(&open.now(), read("curation.units", body)?)?),
            "curation.unit" => |_, open, body, _| answer(&unit(&open.now(), &read("curation.unit", body)?)?),
            "curation.views" => {
                |all, open, body, host| answer(&all.views(open, read("curation.views", body)?, host)?)
            }
            "curation.channel" => {
                |all, open, body, host| answer(&all.channel(open, read("curation.channel", body)?, host)?)
            }
            "curation.split" => |_, open, body, host| answer(&split_off(open, read("curation.split", body)?, host)?),
            "curation.files" => |_, open, body, _| {
                let FilesAsk {} = read("curation.files", body)?;
                answer(&files_of(open.path()).map_err(failed)?)
            },
            "curation.log" => |_, open, body, _| {
                let LogAsk {} = read("curation.log", body)?;
                answer(&open.now().log().file())
            },
            _ => return Err(RuntimeError::NotFound(format!("no call {method} of a curation (see `methods`)"))),
        };
        let (which, body) = which(body)?;
        let (path, named) = match which {
            Which::Doc(doc) => (host.document(&doc)?, doc),
            Which::Path(path) => (host.resolve(&path)?, path),
        };
        let open = self.get(&path).ok_or_else(|| {
            RuntimeError::NotFound(format!("the curation of {named} is not open: open it first (doc.open, `curation`)"))
        })?;
        answers(self, &open, body, host)
    }

    fn views(&self, open: &OpenCuration, ask: ViewsAsk, host: &dyn Host) -> Reply<ViewsDrawn> {
        if ask.wanted.is_empty() || ask.wanted.iter().any(|k| !SIGNAL_VIEWS.contains(k)) {
            return Err(RuntimeError::Invalid(
                "`wanted` is one or more of waveforms, features, feature_grid, template_features".into(),
            ));
        }
        let sorting = open.now().sorting();
        let units = indices(&sorting, &ask.units)?;
        let recording = read_from(host, open.path(), (&ask.recording, &ask.source), &ask.processing)?;
        let info = recording.info();
        let extent = &sorting.units[units[0]].extent.channels;
        let request = ViewsRequest {
            channel: channel_of(&sorting, units[0], ask.channel, info.channels.len())?,
            grid_channels: ask
                .grid_channels
                .unwrap_or_else(|| extent.iter().copied().take(FEATURE_GRID_CHANNELS).collect()),
            settings: PlotSettings { spikes: ask.spikes_per_unit.min(MAX_SPIKES_PER_UNIT), ..Default::default() },
            duration_s: (info.samples as f64 / info.sample_rate_hz()) as f32,
            units,
            wanted: ask.wanted,
        };
        let windows = self.service.windows(&recording, sorting.span());
        let mut views = from_signal(&sorting, &windows, &request, || false);
        // Waveforms and features are always made: only what was asked for is answered
        views.charts.retain(|(kind, _)| request.wanted.contains(kind));
        Ok(ViewsDrawn { charts: views.charts, features: views.features })
    }

    fn channel(&self, open: &OpenCuration, ask: ChannelAsk, host: &dyn Host) -> Reply<ChannelUnits> {
        let sorting = open.now().sorting();
        let units = indices(&sorting, &ask.units)?;
        let recording = read_from(host, open.path(), (&ask.recording, &ask.source), &ask.processing)?;
        let channel = channel_of(&sorting, units[0], ask.channel, recording.info().channels.len())?;
        let request = ChannelRequest { units, channel, spikes_per_unit: ask.spikes_per_unit };
        let windows = self.service.windows(&recording, sorting.span());
        let mut found = channel_units(&sorting, &windows, &request);
        let id = |index: usize| sorting.units[index].info.unit_id;
        found.waves.iter_mut().for_each(|w| w.unit = id(w.unit));
        found.labels.iter_mut().flatten().for_each(|u| *u = id(*u as usize) as u32);
        Ok(found)
    }
}

/// The unit `id` of `sorting`, by index.
fn index_of(sorting: &SortingData, id: usize) -> Reply<usize> {
    let index = i32::try_from(id).ok().and_then(|id| sorting.by_id.get(&id).copied());
    match index.map(|i| (i, sorting.units[i].merged_into)) {
        Some((index, None)) => Ok(index),
        Some((_, Some(into))) => Err(RuntimeError::NotFound(format!(
            "unit {id} was merged away, into unit {}",
            sorting.units[into].info.unit_id
        ))),
        None => Err(RuntimeError::NotFound(format!("there is no unit {id} in this sorting as curated"))),
    }
}

/// The units `ids` by index: at least one.
fn indices(sorting: &SortingData, ids: &[usize]) -> Reply<Vec<usize>> {
    if ids.is_empty() || ids.len() > MAX_UNITS {
        return Err(RuntimeError::Invalid(format!("`units` names {} units: 1 to {MAX_UNITS}", ids.len())));
    }
    ids.iter().map(|&id| index_of(sorting, id)).collect()
}

/// The channel to read: the one asked for, else the largest of the unit at `lead`.
fn channel_of(sorting: &SortingData, lead: usize, asked: Option<usize>, channels: usize) -> Reply<usize> {
    let channel = asked.unwrap_or(sorting.units[lead].info.primary_channel);
    if channel < channels {
        return Ok(channel);
    }
    Err(RuntimeError::Invalid(format!("the recording read has {channels} channels: there is no channel {channel}")))
}

fn units(curated: &Curated, ask: UnitsAsk) -> Reply<UnitsPage> {
    let sorting = curated.sorting();
    // The service's own rows, without its copy of the edits: the document has them
    let all = units_of(&sorting, Vec::new(), &ask.column, ask.descending, ask.label.as_deref()).map_err(failed)?;
    let kept = all.units.len();
    let units = all.units.into_iter().skip(ask.offset).take(ask.limit.min(MAX_ROWS)).collect();
    Ok(UnitsPage { labels: all.labels, total: all.total, kept, units })
}

fn unit(curated: &Curated, ask: &UnitAsk) -> Reply<UnitDetail> {
    let sorting = curated.sorting();
    let index = index_of(&sorting, ask.unit)?;
    let rows = units_of(&sorting, Vec::new(), "unit", false, None).map_err(failed)?.units;
    let row = rows.into_iter().find(|r| r.unit == ask.unit);
    let of = &sorting.units[index];
    let alike = if ask.similar == 0 { Vec::new() } else { similar(&sorting, index, ask.similar) };
    Ok(UnitDetail {
        row: row.ok_or_else(|| RuntimeError::NotFound(format!("unit {} has no row", ask.unit)))?,
        index,
        channel: of.info.primary_channel,
        channels: of.extent.channels.clone(),
        position: sorting.unit_position(index),
        merged_from: merged_parts(curated.edits(), ask.unit).unwrap_or_default(),
        similar: alike
            .into_iter()
            .map(|(u, similarity)| SimilarUnit { unit: sorting.units[u].info.unit_id, similarity })
            .collect(),
    })
}

fn split_off(open: &OpenCuration, ask: SplitAsk, host: &dyn Host) -> Reply<SplitSpikes> {
    if ask.polygon.len() < 3 {
        return Err(RuntimeError::Invalid("a lasso has at least three corners".into()));
    }
    let sorting = open.now().sorting();
    let unit = index_of(&sorting, ask.unit)?;
    let spikes = match &ask.features {
        None if sorting.amplitudes.is_empty() => {
            return Err(RuntimeError::Invalid(
                "this sorting stores no spike amplitudes: split it on the features (`features`)".into(),
            ));
        }
        None => split::spikes_in_polygon(&sorting, unit, &ask.polygon),
        Some(f) => {
            // The snippet the projection was made of
            if f.before.checked_add(f.after) != Some(f.basis.mean.len() as u64) {
                return Err(RuntimeError::Invalid(
                    "`features` is not one `curation.views` answered: `before` + `after` is not its length".into(),
                ));
            }
            let recording = read_from(host, open.path(), (&ask.recording, &ask.source), &ask.processing)?;
            split::spikes_in_feature_polygon(
                &sorting,
                unit,
                f.before,
                f.after,
                &f.basis,
                &ask.polygon,
                recording.info().samples,
                |range, out| recording.read(&[f.channel], range, out),
            )
            .map_err(failed)?
        }
    };
    Ok(SplitSpikes { unit: ask.unit, spikes })
}

#[cfg(test)]
mod tests;
