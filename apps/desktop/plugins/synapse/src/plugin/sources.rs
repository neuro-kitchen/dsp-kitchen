//! What the plugin opens: formats with probe geometry ([`crate::opener`]), synthetic recordings
//! with drifting units, and an NWB file's intervals as epochs.

use std::sync::Arc;

use dspk_app_api::plugin::{SourceOpener, Sources};
use dspk_ops::base::RecordingSource;
use dspk_ops::base::recording::synthetic::{SyntheticParams, SyntheticRecording};

use super::SynapsePlugin;

/// Channels per spiking unit of a synthetic recording (each unit spreads over a few channels).
const SYNTHETIC_CHANNELS_PER_UNIT: usize = 4;
/// Most spiking units of a synthetic recording.
const SYNTHETIC_MAX_UNITS: usize = 64;

impl Sources for SynapsePlugin {
    fn opener(&self) -> Option<&dyn SourceOpener> {
        Some(&self.opener)
    }

    fn makes_synthetic(&self) -> bool {
        true
    }

    fn synthetic(
        &self,
        channels: usize,
        sample_rate: f64,
        duration_sec: f64,
    ) -> Option<anyhow::Result<Arc<dyn RecordingSource>>> {
        let units = (channels / SYNTHETIC_CHANNELS_PER_UNIT).clamp(1, SYNTHETIC_MAX_UNITS);
        let params =
            SyntheticParams { channels, sample_rate_hz: sample_rate, duration_sec, units, ..Default::default() };
        Some(SyntheticRecording::new(params).map(|r| Arc::new(r) as Arc<dyn RecordingSource>).map_err(Into::into))
    }

    fn recording_epochs(&self, path: &std::path::Path, start_sec: f64) -> Vec<dspk_session::epoch::EpochDoc> {
        if !dspk_synapse::io::nwb::is_nwb_zarr(path) {
            return Vec::new();
        }
        let intervals = neuro_io::nwb::read::intervals::read_intervals(path).unwrap_or_else(|e| {
            tracing::warn!("NWB intervals of {}: {e}", path.display());
            Vec::new()
        });
        // dspk's own epochs (written into a recording it converted) are read as dspk's, not here
        let dspks = dspk_session::derived::epochs::nwb_epochs_are_dspks(path);
        intervals
            .into_iter()
            .filter(|i| !(dspks && i.table == "epochs"))
            .filter(|i| i.stop_sec > start_sec)
            .map(|i| {
                // `epochs` → epoch, `trials` → trial: the type; named after the table and row
                let kind = i.table.strip_suffix('s').unwrap_or(&i.table).to_string();
                dspk_session::epoch::EpochDoc {
                    id: String::new(),
                    recording: path.to_path_buf(),
                    name: format!("{kind} {}", i.row + 1),
                    kind,
                    start_sec: (i.start_sec - start_sec).max(0.0),
                    end_sec: i.stop_sec - start_sec,
                    notes: format!("NWB /intervals/{} row {}", i.table, i.row),
                }
            })
            .collect()
    }
}
