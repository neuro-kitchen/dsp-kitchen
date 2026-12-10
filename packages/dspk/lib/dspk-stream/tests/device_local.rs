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
