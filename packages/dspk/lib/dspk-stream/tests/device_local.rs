//! A device as a self-contained unit: its session database (turso, next to its recordings)
//! keeps a threshold change made while recording, with the sample it applies from; a closed loop
//! fires on the device and each firing is logged with its latency; clients' clock comparisons
//! (offset and rate) are kept; and programs on the same machine read the taps from shared memory,
//! the same bytes the network delivers.

use std::collections::HashMap;
use std::time::{Duration, Instant};

use dspk::io::live::GeneratorParams;
use dspk_ops::base::SampleFormat;
use dspk_stream::device::config::{LocalConfig, RecordingConfig, RingConfig, SourceConfig};
use dspk_stream::device::{DeviceConfig, LiveDevice, serve};
use dspk_stream::live::quic::{DeviceClient, live_client_config};
use kitchen_network::auth::{Authority, ClientIdentity, Permission};
use kitchen_network::tls::ServerTrust;

const NAME: &str = "localhost";
const WAIT: Duration = Duration::from_secs(20);
const DEVICE: &str = "local-test";

fn config(data: std::path::PathBuf) -> DeviceConfig {
    DeviceConfig {
        name: format!("{DEVICE}-{}", std::process::id()),
        data,
        listen: "127.0.0.1:0".parse().unwrap(),
        names: vec![NAME.into()],
        runtime: None,
        ring: RingConfig::default(),
        recording: RecordingConfig { chunk_seconds: 0.2, ..Default::default() },
        local: LocalConfig { shm: true, slots: 256 },
        sources: vec![SourceConfig::Generator {
            name: "ephys".into(),
            params: GeneratorParams {
                channels: 4,
                sample_rate_hz: 2000.0,
                block_ms: 5.0,
                format: SampleFormat::I16,
                seed: 3,
                ..Default::default()
            },
        }],
        videos: Vec::new(),
        web: None,
        discovery: dspk_stream::device::config::DiscoveryConfig { announce: false, local_code: false, local_dir: None },
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_device_keeps_its_session_and_shares_its_taps() {
    dspk_stream::init();
    let data = std::env::temp_dir().join(format!("dspk-device-local-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&data);
    let config = config(data.clone());
    let ring = kitchen_stream::shm::path_for(&LocalConfig::ring_name(&config.name, "ephys"));
    let device = LiveDevice::open(config).unwrap();
    let (tx, rx) = tokio::sync::oneshot::channel();
    tokio::spawn(serve(device.clone(), false, move |l| {
        let _ = tx.send(l.addr);
    }));
    let addr = rx.await.unwrap();
    let authority = Authority::open_or_create(&data.join("authority")).unwrap();
    let id =
        ClientIdentity::from_pem(authority.enroll("director", Permission::Control).unwrap().pem.as_bytes()).unwrap();
    let d = DeviceClient::connect(addr, NAME, live_client_config(&ServerTrust::from_identity(&id), Some(&id)).unwrap())
        .await
        .unwrap();
    d.request_control().await.unwrap();

    // A closed loop: crossings of the filtered signal fire the `log` actuator
    let chain = r#"{"dspk_pipeline": 1, "live": {"source": "ephys", "block_ms": 5, "actuate": {"actuator": "log"}},
        "nodes": {"in": {"op": "read"},
                  "hp": {"op": "iir", "band": "highpass", "cutoff": [20], "mode": "forward"},
                  "det": {"op": "crossings", "level": -10, "direction": "falling", "refractory_ms": 5, "tap": "spikes"}},
        "edges": [["in", "hp"], ["hp", "det"]]}"#;
    let r = d.configure(chain, false).await.unwrap();
    assert!(r.refusals.is_empty(), "{:?}", r.refusals);
    let refused = d.configure(&chain.replace(r#""actuator": "log""#, r#""actuator": "laser""#), true).await.unwrap();
    assert!(refused.refusals.iter().any(|r| r.reason.contains("laser")), "an actuator the device lacks");

    let mut net = d.subscribe("ephys", &[]).await.unwrap();
    d.start(true, "local", "").await.unwrap();

    // Shared memory, read on a thread of its own while the network frames come in
    let reader = std::thread::spawn(move || {
        let until = Instant::now() + Duration::from_secs(10);
        let mut r = loop {
            match kitchen_stream::shm::Reader::open(&ring) {
                Ok(r) => break r.from_oldest(),
                Err(_) if Instant::now() < until => std::thread::sleep(Duration::from_millis(10)),
                Err(e) => panic!("no ring at {}: {e}", ring.display()),
            }
        };
        let mut got = HashMap::new();
        let end = Instant::now() + Duration::from_secs(2);
        while Instant::now() < end {
            match r.try_next() {
                Some(x) => {
                    got.insert(x.frame.first_sample, x.frame.data);
                }
                None => std::thread::sleep(Duration::from_micros(200)),
            }
        }
        got
    });
    let mut frames = Vec::new();
    while frames.len() < 100 {
        frames.push(tokio::time::timeout(WAIT, net.next()).await.unwrap().unwrap().unwrap());
    }

    // A threshold change while recording, and two clock exchanges (the second reports the first)
    d.set_parameter("det", "level", "-12").await.unwrap();
    d.clock().await.unwrap();
    tokio::time::sleep(Duration::from_millis(50)).await;
    d.clock().await.unwrap();
    assert!(d.clock_fit().is_some());

    let shm = reader.join().unwrap();
    let matched: Vec<_> = frames.iter().filter_map(|f| shm.get(&f.first_sample).map(|s| (f, s))).collect();
    assert!(matched.len() >= 50, "most network frames are in shared memory too ({} of 100)", matched.len());
    for (f, s) in &matched {
        assert_eq!(&f.data, *s, "sample {}: the same bytes", f.first_sample);
    }

    tokio::time::sleep(Duration::from_millis(500)).await;
    d.stop().await.unwrap();

    let store = device.session_store().expect("a session database");
    store.flush();
    let revisions = store.revisions();
    assert_eq!(revisions.len(), 2, "configure, then the threshold");
    let last = &revisions[1];
    assert_eq!(last.parent, revisions[0].rev_id);
    assert!(last.effective_sample > 0, "applies from a sample of the recording");
    assert!(last.spec_json.contains("-12"), "{}", last.spec_json);
    let parameter = store.events("parameter");
    assert_eq!(parameter.len(), 1);
    assert_eq!(parameter[0].sample, last.effective_sample);
    let fired = store.events("actuate");
    assert!(!fired.is_empty(), "the closed loop fired");
    let first: serde_json::Value = serde_json::from_str(&fired[0].payload_json).unwrap();
    assert_eq!(first["actuator"], "log");
    assert!(first["latency_ns"].as_u64().unwrap() < 1_000_000_000, "{first}");
    let clock = store.clock_rows();
    assert!(!clock.is_empty(), "the client's clock comparison");
    assert_eq!(clock[0].peer, "director");
    assert!(clock[0].rtt_ns > 0);
    let _ = std::fs::remove_dir_all(&data);
}

/// What the rig test asked for: a device previews its raw taps with no chain, lists its taps in
/// its status, keeps the session's settings (history, codec, metadata), answers Stop at once and
/// finishes the files after it (FINISHING), stores events in their binary file, and gives its
/// revisions over the wire.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_device_previews_without_a_chain_and_finishes_after_stop() {
    use dspk_stream::live::wire;
    dspk_stream::init();
    let data = std::env::temp_dir().join(format!("dspk-device-fixes-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&data);
    let mut config = config(data.clone());
    config.name = format!("{DEVICE}-fixes-{}", std::process::id());
    config.local = LocalConfig::default();
    let device = LiveDevice::open(config).unwrap();
    let (tx, rx) = tokio::sync::oneshot::channel();
    tokio::spawn(serve(device.clone(), false, move |l| {
        let _ = tx.send(l.addr);
    }));
    let addr = rx.await.unwrap();
    let authority = Authority::open_or_create(&data.join("authority")).unwrap();
    let id =
        ClientIdentity::from_pem(authority.enroll("director", Permission::Control).unwrap().pem.as_bytes()).unwrap();
    let d = DeviceClient::connect(addr, NAME, live_client_config(&ServerTrust::from_identity(&id), Some(&id)).unwrap())
        .await
        .unwrap();
    d.request_control().await.unwrap();

    // Its taps are in its status before any chain
    let status = d.status().await.unwrap();
    assert!(status.taps.iter().any(|t| t.name == "ephys"), "{:?}", status.taps);

    // The session's settings: checked, kept, and in the status
    let settings = wire::SessionSettings {
        history_seconds: 10.0,
        codec: "none".into(),
        delete_bin: false,
        metadata_json: r#"{"subject_id": "m04", "species": "Mus musculus"}"#.into(),
    };
    assert!(d.set_session(wire::SessionSettings { codec: "lz4".into(), ..settings.clone() }).await.is_err());
    let status = d.set_session(settings.clone()).await.unwrap();
    assert_eq!(status.session.as_ref(), Some(&settings));
    assert!(data.join("session-settings.json").exists());

    // Preview with no chain: the raw tap flows, the head moves, the ring says how much it holds
    let mut net = d.subscribe("ephys", &[]).await.unwrap();
    d.start(false, "", "").await.unwrap();
    tokio::time::timeout(WAIT, net.next()).await.unwrap().unwrap().unwrap();
    tokio::time::sleep(Duration::from_millis(1500)).await;
    let status = d.status().await.unwrap();
    assert!(status.run.as_ref().is_some_and(|r| r.head_sample > 0), "{:?}", status.run);
    let health = status.health.clone().unwrap_or_default();
    assert!(health.ring_seconds_held > 0.0 && health.ring_seconds >= 10.0 - 1e-3, "{health:?}");
    assert!(health.throughput_bytes_per_s > 0.0, "{health:?}");
    d.stop().await.unwrap();

    // A recording with a chain: Stop answers before the files are finished
    let chain = r#"{"dspk_pipeline": 1, "live": {"source": "ephys", "block_ms": 5},
        "nodes": {"in": {"op": "read"},
                  "hp": {"op": "iir", "band": "highpass", "cutoff": [20], "mode": "forward", "tap": "filtered"},
                  "det": {"op": "crossings", "level": -10, "direction": "falling", "refractory_ms": 5, "tap": {"name": "spikes", "record": true}}},
        "edges": [["in", "hp"], ["hp", "det"]]}"#;
    let r = d.configure(chain, false).await.unwrap();
    assert!(r.refusals.is_empty(), "{:?}", r.refusals);
    d.start(true, "fixes", "").await.unwrap();
    tokio::time::sleep(Duration::from_millis(1500)).await;
    let status = d.status().await.unwrap();
    let path = data.join(&status.run.as_ref().unwrap().path);
    assert!(status.health.as_ref().unwrap().nodes.iter().any(|n| n.node == "det"), "{:?}", status.health);
    let asked = Instant::now();
    let answer = d.stop().await.unwrap();
    let took = asked.elapsed();
    let state = wire::DeviceState::try_from(answer.state).unwrap();
    assert!(matches!(state, wire::DeviceState::Finishing | wire::DeviceState::Stopped), "{state:?}");
    assert!(took < Duration::from_secs(2), "Stop answered in {took:?}");
    let until = Instant::now() + WAIT;
    loop {
        let s = d.status().await.unwrap();
        if s.state == wire::DeviceState::Stopped as i32 {
            break;
        }
        assert!(Instant::now() < until, "the files never finished");
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    assert!(path.join("raw.zarr").exists(), "raw.zarr made after Stop");
    assert!(path.join("raw.bin").exists(), "kept: the session said not to delete it");
    let meta: serde_json::Value =
        serde_json::from_slice(&std::fs::read(path.join("session-metadata.json")).unwrap()).unwrap();
    assert_eq!(meta["subject_id"], "m04");
    let events = path.join("spikes.events.bin");
    if events.exists() {
        let (header, _) = dspk_stream::device::events_file::read(&events).unwrap();
        assert_eq!(header["tap"], "spikes");
    }
    // The revisions over the wire
    let revisions = d.revisions().await.unwrap();
    assert!(!revisions.is_empty());
    assert!(!revisions[0].rev_id.is_empty());
    let _ = std::fs::remove_dir_all(&data);
}
