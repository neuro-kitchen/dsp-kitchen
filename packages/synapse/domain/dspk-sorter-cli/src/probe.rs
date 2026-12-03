//! Probe presets the command lines name (`--probe neuropixels1`).

use clap::ValueEnum;
use dspk_synapse::probe::{self, SensorLayout};

/// Default electrode pitch of the HD-EMG grid presets (µm).
pub const DEFAULT_HDEMG_PITCH_UM: f32 = 8_000.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum Preset {
    Neuropixels1,
    Neuropixels2,
    Tetrode,
    Utah,
    Hdemg4x8,
    Hdemg8x8,
}

impl Preset {
    /// The preset's layout; `pitch_um` sets the HD-EMG grids' electrode pitch.
    pub fn layout(self, pitch_um: f32) -> SensorLayout {
        match self {
            Preset::Neuropixels1 => probe::neuropixels_1_0(),
            Preset::Neuropixels2 => probe::neuropixels_2_0(),
            Preset::Tetrode => probe::tetrode(),
            Preset::Utah => probe::utah_array(),
            Preset::Hdemg4x8 => probe::hdemg_4x8(pitch_um),
            Preset::Hdemg8x8 => probe::hdemg_8x8(pitch_um),
        }
    }
}
