//! Plan 3 E2E verification over QUIC + TLS:
//! 1. Preview mode allows hot-swapping causal pipeline topologies (`configure`) and commits
//!    content-addressed git-like revisions.
//! 2. Recording mode locks topology (`configure` refused) while allowing live scalar parameter
//!    adjustments (`set_parameter`), each committed as a clock-bound revision in `session-live.jsonl`.
//! 3. Stopping recording finalizes `raw.bin` -> compressed `raw.zarr`, deletes `raw.bin`, and logs
//!    `"finalized"` alongside the full revision chain.

use std::time::Duration;

use dspk::io::live::{GeneratorParams, RAW_BIN, RAW_ZARR, SessionLog};
use dspk_stream::device::{DeviceConfig, LiveDevice, serve};
use dspk_stream::live::quic::{DeviceClient, live_client_config};
use dspk_stream::live::wire;
use kitchen_network::auth::{Authority, ClientIdentity, Permission};
use kitchen_network::tls::ServerTrust;

const NAME: &str = "localhost";

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn preview_hotswap_recording_lock_scalar_revisions_and_finalize() {
    dspk_stream::init();
    let data = std::env::temp_dir().join(format!("dspk-plan3-e2e-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&data);
    let params =
        GeneratorParams { channels: 4, sample_rate_hz: 1000.0, block_ms: 10.0, seed: 11, ..Default::default() };
    let mut config = DeviceConfig::generator(data.clone(), "127.0.0.1:0".parse().unwrap(), params);
    config.discovery =
        dspk_stream::device::config::DiscoveryConfig { announce: false, local_code: false, local_dir: None };
    config.recording.overwrite_existing = true;
    let device = LiveDevice::open(config).unwrap();
    let device_ref = device.clone();
    let (tx, rx) = tokio::sync::oneshot::channel();
    tokio::spawn(serve(device, false, move |l| {
        let _ = tx.send(l.addr);
    }));
    let addr = rx.await.unwrap();

    let authority = Authority::open_or_create(&data.join("authority")).unwrap();
    let director_id =
        ClientIdentity::from_pem(authority.enroll("director", Permission::Control).unwrap().pem.as_bytes()).unwrap();
    let cfg = live_client_config(&ServerTrust::from_identity(&director_id), Some(&director_id)).unwrap();
    let director = DeviceClient::connect(addr, NAME, cfg).await.unwrap();
    director.request_control().await.unwrap();

    // 1. Deposit initial causal chain (rev #1) and start Preview
    let chain1 = r#"{"dspk_pipeline": 1, "live": {"block_ms": 10},
        "nodes": {
            "in": {"op": "read"},
            "hp": {"op": "iir", "band": "highpass", "cutoff": [5], "mode": "forward", "tap": "hp"},
            "spikes": {"op": "crossings", "level": -50, "direction": "falling", "refractory_ms": 1, "tap": "spikes"}
        },
        "edges": [["in", "hp"], ["hp", "spikes"]]}"#;
    let res1 = director.configure(chain1, false).await.unwrap();
    assert!(res1.refusals.is_empty());
    director.start(false, "preview-check", "").await.unwrap();
    tokio::time::sleep(Duration::from_millis(120)).await;

    // 2. While in Preview, hot-swapping topology is ALLOWED (commits rev #2)
    let chain2 = r#"{"dspk_pipeline": 1, "live": {"block_ms": 10},
        "nodes": {
            "in": {"op": "read"},
            "hp": {"op": "iir", "band": "highpass", "cutoff": [10], "mode": "forward", "tap": "hp"},
            "spikes": {"op": "crossings", "level": -60, "direction": "falling", "refractory_ms": 1, "tap": "spikes"}
        },
        "edges": [["in", "hp"], ["hp", "spikes"]]}"#;
    let res2 = director.configure(chain2, false).await.unwrap();
    assert!(res2.refusals.is_empty());
    assert_eq!(device_ref.revisions().len(), 2);

    // Stop Preview, start Recording
    director.stop().await.unwrap();
    let rec_status = director.start(true, "plan3_rec", "").await.unwrap();
    let rec_rel = rec_status.run.as_ref().unwrap().path.clone();
    tokio::time::sleep(Duration::from_millis(200)).await;

    // 3. During Recording, topology configure MUST be refused!
    let lock_code = director
        .request_coded(wire::live_request::Kind::Configure(wire::ConfigureChain {
            spec_json: chain1.into(),
            dry_run: false,
        }))
        .await
        .unwrap()
        .unwrap_err()
        .code;
    assert_eq!(lock_code, wire::ErrorCode::WrongState, "topology must be locked during Recording");

    // 4. During Recording, scalar parameter adjustment MUST succeed and commit rev #3!
    director.set_parameter("spikes", "level", "-75").await.unwrap();
    tokio::time::sleep(Duration::from_millis(150)).await;
    let revs = device_ref.revisions();
    assert_eq!(revs.len(), 3);
    assert_eq!(revs[2].change_type, "set_scalar");
    assert_eq!(revs[2].parent_rev.as_deref(), Some(revs[1].rev_id.as_str()));
    assert!(revs[2].effective_sample > 0, "scalar revision must be clock-bound to a positive sample index");

    // 5. Stop Recording -> verifies raw.bin -> compressed raw.zarr + raw.bin deleted + session log
    director.stop().await.unwrap();
    // Stop answers at once; the files are finished after it (FINISHING meanwhile)
    let until = std::time::Instant::now() + Duration::from_secs(60);
    while director.status().await.unwrap().state != wire::DeviceState::Stopped as i32 {
        assert!(std::time::Instant::now() < until, "the files never finished");
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    let rec_dir = data.join(&rec_rel);
    assert!(rec_dir.join(RAW_ZARR).exists(), "raw.zarr must exist after stop");
    assert!(!rec_dir.join(RAW_BIN).exists(), "raw.bin must be deleted after verified finalization");

    let (entries, cut) = SessionLog::read(&rec_dir).unwrap();
    assert!(!cut);
    assert!(entries.iter().any(|e| e.kind == "revision"), "session log must record git-like revision");
    assert!(entries.iter().any(|e| e.kind == "finalized"), "session log must record bin->zarr finalization");
    assert!(entries.iter().any(|e| e.kind == "stop"), "session log must record clean stop");

    director.finish().await;
    let _ = std::fs::remove_dir_all(&data);
}
