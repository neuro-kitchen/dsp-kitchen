//! Multi-device Control-Plane Coordinator (`dspk-coordinator`).
//!
//! Coordinates independent device containers (e.g. `dspk-ephys`, `dspk-video`, `dspk-arduino`)
//! strictly on the **control plane**:
//! - Device registry & health snapshots
//! - Synchronized `Start` / `Stop` / `Mark` fan-out
//! - Periodic `ClockPing`/`ClockPong` offset logging across devices
//! - Aggregated Turso `session.db` (`events`, `markers`, `clock_sync`, `timeline_bins`)
//!
//! High-rate tap data (`TAP_KIND_SAMPLES`, `TAP_KIND_VIDEO`) NEVER flows through the coordinator;
//! viewers subscribe directly to each device container over QUIC for sub-millisecond delivery.

use std::net::SocketAddr;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

use crate::device::session_db::{SessionEventRow, TimelineBinRow, TursoSessionDb};

/// Endpoint of one managed device container in a rig.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RigDeviceEndpoint {
    pub name: String,
    pub modality: String,
    pub address: SocketAddr,
    #[serde(default = "default_server_name")]
    pub server_name: String,
}

fn default_server_name() -> String {
    "localhost".into()
}

/// Configuration file (`coordinator.toml`) for `dspk-coordinator`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CoordinatorConfig {
    pub rig_name: String,
    pub data_dir: PathBuf,
    #[serde(default = "default_coord_listen")]
    pub listen: SocketAddr,
    pub devices: Vec<RigDeviceEndpoint>,
}

fn default_coord_listen() -> SocketAddr {
    SocketAddr::from(([127, 0, 0, 1], 50050))
}

impl CoordinatorConfig {
    pub fn from_file(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
        toml::from_str(&raw).with_context(|| format!("parse {}", path.display()))
    }

    pub fn session_db_path(&self) -> PathBuf {
        self.data_dir.join("session.db")
    }
}

/// Runtime state of the control-plane coordinator.
pub struct RigCoordinator {
    config: CoordinatorConfig,
    db: TursoSessionDb,
}

impl RigCoordinator {
    pub async fn open(config: CoordinatorConfig) -> Result<Self> {
        let db = TursoSessionDb::open(config.session_db_path()).await?;
        Ok(Self { config, db })
    }

    pub fn config(&self) -> &CoordinatorConfig {
        &self.config
    }

    pub fn db(&self) -> &TursoSessionDb {
        &self.db
    }

    /// Records a synchronized rig-wide lifecycle event (`start`, `stop`, `mark`) in Turso.
    pub async fn record_rig_event(&self, unix_ns: u64, kind: &str, payload_json: &str) -> Result<()> {
        self.db
            .insert_event(&SessionEventRow {
                unix_ns,
                sample: 0,
                device: self.config.rig_name.clone(),
                level: "info".into(),
                kind: kind.into(),
                payload_json: payload_json.into(),
            })
            .await
    }

    /// Records the coordinator's clock comparison with `device`: offset (device minus
    /// coordinator), round trip, and rate (ppm).
    pub async fn record_clock_offset(
        &self,
        unix_ns: u64,
        device: &str,
        offset_ns: i64,
        rtt_ns: u64,
        rate_ppm: f64,
    ) -> Result<()> {
        self.db
            .insert_clock_sync(&crate::device::session_db::ClockSyncRow {
                unix_ns,
                device: device.into(),
                peer: self.config.rig_name.clone(),
                offset_ns,
                rtt_ns,
                rate_ppm,
            })
            .await
    }

    /// Ingests a 1-second timeline summary bin from a managed device container.
    pub async fn record_timeline_bin(&self, bin: &TimelineBinRow) -> Result<()> {
        self.db.insert_timeline_bin(bin).await
    }

    /// Returns the unified morning-reconnect timeline overview across all devices (or one device).
    pub async fn timeline_overview(&self, device: &str, max_bins: usize) -> Result<Vec<TimelineBinRow>> {
        self.db.query_timeline_bins(device, max_bins).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn coordinator_parses_config_and_aggregates_timeline() {
        let dir = std::env::temp_dir().join(format!("dspk_coord_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let cfg = CoordinatorConfig {
            rig_name: "rig-test".into(),
            data_dir: dir.clone(),
            listen: default_coord_listen(),
            devices: vec![
                RigDeviceEndpoint {
                    name: "ephys-01".into(),
                    modality: "ephys".into(),
                    address: "127.0.0.1:50060".parse().unwrap(),
                    server_name: "localhost".into(),
                },
                RigDeviceEndpoint {
                    name: "video-01".into(),
                    modality: "video".into(),
                    address: "127.0.0.1:50061".parse().unwrap(),
                    server_name: "localhost".into(),
                },
            ],
        };
        let coord = RigCoordinator::open(cfg).await.unwrap();
        coord.record_rig_event(1000, "start", r#"{"devices":2}"#).await.unwrap();
        coord.record_clock_offset(1001, "video-01", -12_000, 180_000, 3.5).await.unwrap();
        coord
            .record_timeline_bin(&TimelineBinRow {
                device: "ephys-01".into(),
                bin_idx: 0,
                start_sample: 0,
                end_sample: 30_000,
                min_val: -42.0,
                max_val: 58.0,
                rms: 11.5,
                dropped: 0,
            })
            .await
            .unwrap();
        let bins = coord.timeline_overview("", 100).await.unwrap();
        assert_eq!(bins.len(), 1);
        assert_eq!(bins[0].device, "ephys-01");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
