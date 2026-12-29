//! DSP App plugin for electrophysiology. Adds to the core app:
//! - formats with probe geometry (SpikeGLX, NWB through `dspk_synapse::io`), the probe as a
//!   channel layout (shanks, sites) — [`opener`];
//! - synthetic recordings (noise, hum, drifting units);
//! - sortings (`.sorting.zarr`) linked to a view (`views[i].plugins.synapse.sorting`), loaded
//!   once and indexed by time — [`sorting`];
//! - the spike highlight over traces: the trace faint, each spike in its unit's colour over its
//!   template's extent (samples and channels), unit toggles;
//! - sorting from the app through the separate sorter programs — [`sort`], on
//!   [`dspk_electrophysiology::sorting`];
//! - the sortings of Explore's Timeline panel, and opening one — [`explore_section`];
//! - the Spike sorting workspace — [`spikes`]: **Sort** (the installed sorters, their settings,
//!   runs on a part of the recording, the result as unit cards and clusters per channel) and
//!   **Curate** (Phy style: unit table, waveforms, features, correlograms, similarity; labels and
//!   merges kept as a log in the store, [`curation`]), on the same runs;
//! - the bottom strip of both modes: a simple trace view or raster over the shared timeline —
//!   [`strip`];
//! - the plugin's state (sortings loaded, their curation, the mode) — [`state`].

pub mod aligned;
pub mod curation;
pub mod explore_section;
pub mod opener;
pub mod plots;
mod plugin;
mod programs;
pub mod sort;
pub mod sorting;
pub mod spikes;
pub mod state;
pub mod strip;
pub mod table;
pub mod templates;
mod thumbnails;

use std::path::PathBuf;

use dspk_session::session::ViewDoc;

pub use plugin::SynapsePlugin;
pub use state::{SynapseEvent, SynapseState, state};

/// The plugin's key in the session document (`views[i].plugins.synapse`).
pub const ID: &str = "synapse";
/// Spikes are highlighted while the window is at most this long (s): longer, they would cover
/// the traces.
pub const OVERLAY_MAX_SEC: f64 = 30.0;

/// The `.sorting.zarr` linked to `view`, if any.
pub fn sorting_of(view: &ViewDoc) -> Option<PathBuf> {
    view.plugins.get(ID)?.get("sorting")?.as_str().map(PathBuf::from)
}

/// The sortings made for `view` from the Sorting workspace (its runs), oldest first.
pub fn runs_of(view: &ViewDoc) -> Vec<PathBuf> {
    view.plugins
        .get(ID)
        .and_then(|d| d.get("runs"))
        .and_then(|r| r.as_array())
        .map(|a| a.iter().filter_map(|p| p.as_str().map(PathBuf::from)).collect())
        .unwrap_or_default()
}

/// `view`'s plugin data with `sorting` linked (`None`: unlinked) and `run` added to its runs.
pub fn plugin_data(
    view: &ViewDoc,
    sorting: Option<&std::path::Path>,
    run: Option<&std::path::Path>,
) -> serde_json::Value {
    let mut runs = runs_of(view);
    if let Some(r) = run {
        if !runs.iter().any(|p| p == r) {
            runs.push(r.to_path_buf());
        }
    }
    let mut data = serde_json::Map::new();
    if let Some(s) = sorting {
        data.insert("sorting".into(), serde_json::json!(s));
    }
    if !runs.is_empty() {
        data.insert("runs".into(), serde_json::json!(runs));
    }
    if data.is_empty() { serde_json::Value::Null } else { serde_json::Value::Object(data) }
}

#[cfg(test)]
mod icon_tests {
    /// Every icon this plugin names is in the assets the apps ship (the core's
    /// `dspk_app_api::ui::assets::app_assets`): a name missing there draws nothing.
    #[test]
    fn every_icon_used_is_bundled() {
        let roots = [concat!(env!("CARGO_MANIFEST_DIR"), "/src")];
        kitchen_ui::icons::assert_icons_bundled(&dspk_app_api::ui::assets::app_assets(), &roots);
    }
}
