//! `dspk-coordinator`: headless control-plane coordinator for multi-device Podman rigs.
//!
//! Coordinates independent device containers (`dspk-ephys`, `dspk-video`, `dspk-arduino`) on the
//! control plane only: manages the device registry, fans out synchronized `Start`/`Stop`/`Mark`,
//! logs periodic `ClockPing` offsets, and maintains the unified Turso `session.db` (including
//! 1-second `timeline_bins` for instant morning-reconnect Timeline overview).
//!
//! High-rate tap streams NEVER pass through this binary; viewers subscribe directly to each
//! device container over QUIC.

use std::path::PathBuf;

use anyhow::Result;
use clap::Parser;
use dspk_stream::device::{CoordinatorConfig, RigCoordinator};
use dspk_stream::live::unix_now_ns;

#[derive(Parser, Debug)]
#[command(name = "dspk-coordinator", about = "Control-plane coordinator for multi-device dspk rigs")]
struct Args {
    /// Path to coordinator.toml
    #[arg(long)]
    config: PathBuf,

    /// Print rig status + Turso session.db timeline summary and exit (for smoke tests / CLI)
    #[arg(long)]
    summary: bool,
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "dspk_coordinator=info,info".into()),
        )
        .init();

    let args = Args::parse();
    let cfg = CoordinatorConfig::from_file(&args.config)?;
    let coord = RigCoordinator::open(cfg.clone()).await?;

    coord
        .record_rig_event(
            unix_now_ns(),
            "coordinator_ready",
            &serde_json::json!({
                "rig": cfg.rig_name,
                "devices": cfg.devices,
            })
            .to_string(),
        )
        .await?;

    tracing::info!(
        rig = %cfg.rig_name,
        db = %coord.db().path().display(),
        devices = cfg.devices.len(),
        "dspk-coordinator ready (control plane only)"
    );
    for dev in &cfg.devices {
        tracing::info!(device = %dev.name, modality = %dev.modality, addr = %dev.address, "registered rig device");
    }

    if args.summary {
        let bins = coord.timeline_overview("", 200).await?;
        println!(
            "rig={} db={} devices={} timeline_bins={}",
            cfg.rig_name,
            coord.db().path().display(),
            cfg.devices.len(),
            bins.len()
        );
        return Ok(());
    }

    tokio::signal::ctrl_c().await?;
    coord.record_rig_event(unix_now_ns(), "coordinator_stop", "{}").await?;
    tracing::info!("dspk-coordinator stopped");
    Ok(())
}
