//! Probes: neuro-io's geometry types (sites, layouts, as files record them) with what synapse
//! adds: nominal presets, shank groups and labels, probe wiring files, nearest-site tables, and the
//! formats that carry a probe ([`ProbeSource`]).

pub mod groups;
pub mod neighbors;
pub mod presets;
mod source;
pub mod wiring;

use dspk_ops::base::{DspError, DspResult};

/// `(x, y)` µm of every contact, in the layout's order.
pub fn positions_xy(layout: &SensorLayout) -> Vec<[f32; 2]> {
    layout.sites().iter().map(|s| [s.position.x_um, s.position.y_um]).collect()
}

/// Refuses a probe that does not have one site per recording channel.
///
/// # Errors
///
/// [`DspError::InvalidConfig`] naming both counts.
pub fn check_channel_count(layout: &SensorLayout, channels: usize) -> DspResult<()> {
    if layout.total_channels() == channels {
        return Ok(());
    }
    Err(DspError::InvalidConfig(format!("probe has {} sites, recording {channels} channels", layout.total_channels())))
}

pub use groups::{ShankGroup, ShankLayout};
pub use neighbors::{find_k_nearest_neighbors, precompute_knn_table};
/// Sites and layouts: neuro-io's types.
pub use neuro_io::probe::sensor::SensorLayout;
pub use neuro_io::probe::site::{Position3D, SensorSite};
pub use presets::{hdemg_4x8, hdemg_8x8, hdemg_grid, neuropixels_1_0, neuropixels_2_0, tetrode, utah_array};
pub use source::{ProbeSource, probe_of};
pub use wiring::{ProbeWiring, Rewire, parse_probe_wiring, read_probe_wiring};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn positions_and_channel_count_follow_the_layout() {
        let layout = SensorLayout::new(
            "2ch",
            vec![
                SensorSite::new(0, Position3D::new(1.0, 2.0, 9.0), 0),
                SensorSite::new(1, Position3D::new(3.0, 4.0, 9.0), 0),
            ],
        );
        assert_eq!(positions_xy(&layout), [[1.0, 2.0], [3.0, 4.0]]);
        assert!(check_channel_count(&layout, 2).is_ok());
        let err = check_channel_count(&layout, 3).unwrap_err().to_string();
        assert!(err.contains("probe has 2 sites, recording 3 channels"), "{err}");
    }
}
