//! Declarative hardware device contract (`device.contract.json`): describes what a new sensor or
//! hardware adapter provides (modality, channels, nominal rate, supported dtypes, recommended
//! chunk length, and closed-loop actuator ports) so `dspk-device` and `dspk-live` can onboard
//! pre-built hardware templates (Arduino PPG, Intan, ONIX FPGA, cameras) without custom app code.

use std::path::Path;

use dspk_ops::base::{DspError, DspResult, SampleFormat};
use serde::{Deserialize, Serialize};

/// Data modality emitted by a hardware source.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Modality {
    Timeseries,
    Video,
    Events,
}

/// A closed-loop output / actuator exposed by a hardware device (e.g. TTL trigger, stimulator).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActuatorPort {
    pub name: String,
    pub kind: String,
    pub max_rate_hz: Option<u32>,
}

/// Versioned declarative contract for a hardware device template (`device.contract.json`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeviceContract {
    pub contract_version: u32,
    pub id: String,
    pub display_name: String,
    pub modality: Modality,
    pub wire_protocol: String,
    pub channels: Vec<String>,
    pub sample_rate_hz: f64,
    pub default_format: SampleFormat,
    pub supported_formats: Vec<SampleFormat>,
    /// Recommended Zarr chunk length in seconds (e.g. 1.0 s for 30 kHz ephys, 10–30 s for slow PPG).
    pub recommended_chunk_seconds: f64,
    /// Recommended container tier (`lite` | `gpu` | `fpga`).
    pub container_tier: String,
    #[serde(default)]
    pub actuators: Vec<ActuatorPort>,
}

impl DeviceContract {
    pub fn from_file(path: &Path) -> DspResult<Self> {
        let text = std::fs::read_to_string(path).map_err(|e| DspError::Io(format!("{}: {e}", path.display())))?;
        let contract: Self =
            serde_json::from_str(&text).map_err(|e| DspError::InvalidConfig(format!("{}: {e}", path.display())))?;
        contract.validate()?;
        Ok(contract)
    }

    pub fn validate(&self) -> DspResult<()> {
        if self.contract_version != 1 {
            return Err(DspError::InvalidConfig(format!(
                "unsupported device contract_version {} (expected 1)",
                self.contract_version
            )));
        }
        if self.id.trim().is_empty() || self.channels.is_empty() {
            return Err(DspError::InvalidConfig("device contract needs non-empty id and channels".into()));
        }
        if !(self.sample_rate_hz > 0.0) || !(self.recommended_chunk_seconds > 0.0) {
            return Err(DspError::InvalidConfig(
                "sample_rate_hz and recommended_chunk_seconds must be positive".into(),
            ));
        }
        if !self.supported_formats.contains(&self.default_format) {
            return Err(DspError::InvalidConfig("default_format must be listed in supported_formats".into()));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_arduino_ppg_contract_json() {
        let json = r#"{
            "contract_version": 1,
            "id": "arduino-max30102-ppg",
            "display_name": "Arduino Uno + MAX30102 PPG",
            "modality": "timeseries",
            "wire_protocol": "dskf/1",
            "channels": ["red", "ir"],
            "sample_rate_hz": 400.0,
            "default_format": "i32",
            "supported_formats": ["i16", "i32"],
            "recommended_chunk_seconds": 15.0,
            "container_tier": "lite",
            "actuators": [{ "name": "led_sync", "kind": "ttl", "max_rate_hz": 100 }]
        }"#;
        let c: DeviceContract = serde_json::from_str(json).unwrap();
        c.validate().unwrap();
        assert_eq!(c.modality, Modality::Timeseries);
        assert_eq!(c.actuators.len(), 1);
    }
}
