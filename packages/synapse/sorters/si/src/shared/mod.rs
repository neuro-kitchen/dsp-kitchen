//! What SpyKING CIRCUS 2 and Tridesclous 2 share beyond `dspk-synapse`: SpikeInterface's isosplit
//! ([`isosplit`]) and waveform cutting around peaks ([`waveforms`]), and the steps both runs are
//! made of: [`preprocessing`], [`features`], [`window_matching`], [`final_merge`], [`result`].

pub mod features;
pub mod final_merge;
pub mod isosplit;
pub mod preprocessing;
pub mod result;
#[cfg(test)]
pub(crate) mod testing;
pub mod waveforms;
pub mod window_matching;

pub use isosplit::{IsosplitOptions, isocut, isosplit_from_labels, isosplit_si, kmeans2_points};
pub use waveforms::PeakWaveforms;
