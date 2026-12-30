//! What a page has its server read from a recording ([`OnServer`]): the waveforms and features of a
//! sorting's units, and the spikes inside a lasso. Asked of the document open in the server's core
//! (`curation.*`, units by id), or, for a server that has none, of its curation plugin, with this
//! page's edits (units by index).

use std::path::Path;

use dspk_app_api::data::remote::parse_uri;
use dspk_app_api::platform::remote;
use dspk_electrophysiology::curation::channel::{ChannelCall, ChannelRequest, ChannelUnits};
use dspk_electrophysiology::curation::methods::{SplitSpikes, ViewsDrawn};
use dspk_electrophysiology::curation::service::{PLUGIN, SplitCall, ViewsCall};
use dspk_electrophysiology::curation::views::{FeatureBasis, SIGNAL_VIEWS, Views, ViewsRequest};
use dspk_session::session::ViewDoc;
use kitchen_client::Caller;
use serde::de::DeserializeOwned;
use serde_json::{Value, json};

use super::SynapseState;
use super::curation::caller;
use super::desk::Desk;
use crate::curation::CurationOp;
use crate::sorting::SortingData;

/// How a page reads, on its server, the recording of the sorting it shows.
pub struct OnServer {
    /// The sorting, under the server's data root.
    path: String,
    ask: Ask,
    /// The view's enabled steps (pipeline nodes in JSON); none for the signal as stored.
    processing: Vec<String>,
}

enum Ask {
    Core { caller: Caller, doc: String, recording: Option<String>, source: Option<String> },
    Plugin { ops: Vec<CurationOp> },
}

impl SynapseState {
    /// How the recording of the sorting at `path` is read for `view`; `None`: it is read here.
    /// `source`: the signal picked instead of the view's. `raw`: without the view's processing.
    pub fn on_server_reads(
        &self,
        path: &Path,
        view: Option<&ViewDoc>,
        source: Option<String>,
        raw: bool,
    ) -> Option<OnServer> {
        if !remote::served() {
            return None;
        }
        let open = self.open.get(path)?;
        let ask = match &open.desk {
            Some(Desk::Server) => Ask::Core {
                caller: caller(),
                doc: open.info.doc.clone(),
                recording: view.and_then(|v| parse_uri(&v.recording.path)).map(|(_, path)| path),
                source: source.or_else(|| view.and_then(|v| v.recording.source.clone())),
            },
            _ => Ask::Plugin { ops: self.edits(path).to_vec() },
        };
        let steps = view.filter(|_| !raw).map(|v| v.ops.iter().filter(|o| o.enabled)).into_iter().flatten();
        Some(OnServer {
            path: path.to_string_lossy().into_owned(),
            ask,
            processing: steps.filter_map(|o| serde_json::to_string(&o.node).ok()).collect(),
        })
    }
}

/// The ids of the units at `indices`.
fn ids(sorting: &SortingData, indices: &[usize]) -> Vec<usize> {
    indices.iter().filter_map(|&u| sorting.units.get(u)).map(|u| u.info.unit_id).collect()
}

/// The index of the unit `id` in `sorting`.
fn index(sorting: &SortingData, id: usize) -> Option<usize> {
    sorting.by_id.get(&i32::try_from(id).ok()?).copied()
}

/// The units of a channel as the core answers them (by id), by their index in `sorting`.
fn by_index(sorting: &SortingData, mut found: ChannelUnits) -> ChannelUnits {
    found.waves.retain_mut(|w| index(sorting, w.unit).map(|u| w.unit = u).is_some());
    for label in &mut found.labels {
        *label = label.and_then(|id| index(sorting, id as usize)).map(|u| u as u32);
    }
    found
}

async fn plugin<T: DeserializeOwned>(method: &str, call: &impl serde::Serialize) -> Result<T, String> {
    let body = serde_json::to_vec(call).map_err(|e| e.to_string())?;
    let reply = remote::plugin_call(PLUGIN, method, body).await.map_err(|e| format!("{e:#}"))?;
    serde_json::from_slice(&reply).map_err(|e| e.to_string())
}

/// The core's call `method` of the document, with what it reads from.
async fn core<T: DeserializeOwned>(
    method: &str,
    (caller, doc, recording, source): (&Caller, &str, &Option<String>, &Option<String>),
    processing: &[String],
    mut body: Value,
) -> Result<T, String> {
    body["doc"] = json!(doc);
    body["processing"] = json!(processing);
    body["recording"] = json!(recording);
    body["source"] = json!(source);
    let answer = Desk::Server.method(caller, method, body).await.map_err(|e| e.to_string())?;
    serde_json::from_value(answer).map_err(|e| e.to_string())
}

impl OnServer {
    /// The views of `request` that read the signal.
    pub async fn views(self, sorting: &SortingData, request: ViewsRequest) -> Result<Views, String> {
        match self.ask {
            Ask::Core { caller, doc, recording, source } => {
                let wanted: Vec<_> = request.wanted.iter().filter(|k| SIGNAL_VIEWS.contains(k)).collect();
                let body = json!({
                    "units": ids(sorting, &request.units),
                    "wanted": wanted,
                    "spikes_per_unit": request.settings.spikes,
                    "channel": request.channel,
                    "grid_channels": request.grid_channels,
                });
                let from = (&caller, doc.as_str(), &recording, &source);
                let drawn: ViewsDrawn = core("curation.views", from, &self.processing, body).await?;
                Ok(Views { charts: drawn.charts, features: drawn.features, ..Views::default() })
            }
            Ask::Plugin { ops } => {
                plugin("views", &ViewsCall { path: self.path, ops, request, processing: self.processing }).await
            }
        }
    }

    /// The units of one channel.
    pub async fn channel(self, sorting: &SortingData, request: ChannelRequest) -> Result<ChannelUnits, String> {
        match self.ask {
            Ask::Core { caller, doc, recording, source } => {
                if request.units.is_empty() {
                    return Ok(ChannelUnits::default());
                }
                let body = json!({
                    "units": ids(sorting, &request.units),
                    "channel": request.channel,
                    "spikes_per_unit": request.spikes_per_unit,
                });
                let from = (&caller, doc.as_str(), &recording, &source);
                core("curation.channel", from, &self.processing, body).await.map(|found| by_index(sorting, found))
            }
            Ask::Plugin { ops } => {
                plugin("channel", &ChannelCall { path: self.path, ops, request, processing: self.processing }).await
            }
        }
    }

    /// The sample times of the spikes of the unit at `unit` inside `polygon`, drawn on its
    /// amplitudes, or on its `features`.
    pub async fn split(
        self,
        sorting: &SortingData,
        unit: usize,
        polygon: Vec<(f32, f32)>,
        features: Option<FeatureBasis>,
    ) -> Result<Vec<u64>, String> {
        match self.ask {
            Ask::Core { caller, doc, recording, source } => {
                let id = sorting.units.get(unit).map(|u| u.info.unit_id).ok_or("the unit is gone")?;
                let body = json!({ "unit": id, "polygon": polygon, "features": features });
                let from = (&caller, doc.as_str(), &recording, &source);
                let found: SplitSpikes = core("curation.split", from, &self.processing, body).await?;
                Ok(found.spikes)
            }
            Ask::Plugin { ops } => {
                let processing = self.processing;
                plugin("split", &SplitCall { path: self.path, ops, unit, polygon, features, processing }).await
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use dspk_electrophysiology::curation::channel::UnitWave;
    use dspk_synapse::curation::sorting::testing::sorting_of_units;

    use super::*;

    #[test]
    fn the_cores_units_are_found_by_index() {
        let sorting = sorting_of_units(&[(5, 0, 3), (9, 0, 2)]);
        assert_eq!(ids(&sorting, &[1, 0, 7]), [9, 5]);
        let wave = |unit| UnitWave { unit, ..Default::default() };
        let found = ChannelUnits {
            waves: vec![wave(9), wave(4), wave(5)],
            points: vec![[0., 0.]; 3],
            labels: vec![Some(9), None, Some(4)],
        };
        let found = by_index(&sorting, found);
        assert_eq!(found.waves.iter().map(|w| w.unit).collect::<Vec<_>>(), [1, 0]);
        assert_eq!(found.labels, [Some(1), None, None]);
    }
}
