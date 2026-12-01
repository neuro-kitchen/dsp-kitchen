//! Probes: neuro-io's geometry types (sites, layouts, as files record them) with what synapse
//! adds: nominal presets, shank groups and labels, probe wiring files, nearest-site tables, and the
//! formats that carry a probe ([`ProbeSource`]).

pub mod groups;
pub mod neighbors;
pub mod presets;
mod source;
pub mod wiring;

pub use groups::{ShankGroup, ShankLayout};
pub use neighbors::{find_k_nearest_neighbors, precompute_knn_table};
/// Sites and layouts: neuro-io's types.
pub use neuro_io::probe::sensor::SensorLayout;
pub use neuro_io::probe::site::{Position3D, SensorSite};
pub use presets::{hdemg_4x8, hdemg_8x8, hdemg_grid, neuropixels_1_0, neuropixels_2_0, tetrode, utah_array};
pub use source::{ProbeSource, probe_of};
pub use wiring::{ProbeWiring, Rewire, parse_probe_wiring, read_probe_wiring};
