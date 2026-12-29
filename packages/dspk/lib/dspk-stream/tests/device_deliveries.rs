//! The fast deliveries end to end, through kitchen-stream: three subscriptions on one connection
//! (two by QUIC datagram, one by per-frame deadline) each get only their own tap's frames, and a
//! datagram frame is byte for byte the block a reliable subscription on another connection gets.
//! (Before kitchen-stream, each subscription read every datagram and stream of the connection, so
//! two of them dropped each other's frames.)

use std::collections::HashMap;
use std::time::Duration;

use dspk::io::live::GeneratorParams;
use dspk_ops::base::SampleFormat;
use dspk_stream::device::config::{RecordingConfig, RingConfig, SourceConfig};
use dspk_stream::device::{DeviceConfig, LiveDevice, serve};
use dspk_stream::live::quic::{DeviceClient, TapReceiver, live_client_config};
use dspk_stream::live::wire::{self, DeliveryMode};
use kitchen_network::auth::{Authority, ClientIdentity, Permission};
use kitchen_network::tls::ServerTrust;

const NAME: &str = "localhost";
const WAIT: Duration = Duration::from_secs(20);
const FRAMES: usize = 30;

fn generator(channels: usize, rate: f64, format: SampleFormat, seed: u64) -> GeneratorParams {
    GeneratorParams { channels, sample_rate_hz: rate, block_ms: 5.0, format, seed, ..Default::default() }
}

fn config(data: std::path::PathBuf) -> DeviceConfig {
    DeviceConfig {
        name: "deliveries".into(),
        data,
        listen: "127.0.0.1:0".parse().unwrap(),
        names: vec![NAME.into()],
        runtime: None,
        ring: RingConfig::default(),
        recording: RecordingConfig { chunk_seconds: 0.2, ..Default::default() },
        local: Default::default(),
        sources: vec![
            SourceConfig::Generator { name: "ephys".into(), params: generator(4, 2000.0, SampleFormat::I16, 3) },
            SourceConfig::Generator { name: "emg".into(), params: generator(2, 1000.0, SampleFormat::F32, 5) },
            SourceConfig::Generator { name: "ppg".into(), params: generator(2, 400.0, SampleFormat::F16, 7) },
        ],
        videos: Vec::new(),
        web: None,
        discovery: dspk_stream::device::config::DiscoveryConfig { announce: false, local_code: false, local_dir: None },
    }
}

async fn client(addr: std::net::SocketAddr, identity: &ClientIdentity) -> DeviceClient {
    let config = live_client_config(&ServerTrust::from_identity(identity), Some(identity)).unwrap();
    DeviceClient::connect(addr, NAME, config).await.unwrap()
}

async fn take(tap: &mut TapReceiver, n: usize) -> Vec<wire::TapFrame> {
    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        out.push(tokio::time::timeout(WAIT, tap.next()).await.expect("a frame in time").unwrap().expect("open"));
    }
    out
}

/// Each frame holds `channels × count` values of `bytes` each, and none is missing: on one machine
/// nothing is late, so every block arrives, each starting where the last one ended.
fn check(frames: &[wire::TapFrame], channels: usize, bytes: usize, what: &str) {
    for f in frames {
        assert_eq!(f.data.len(), channels * f.count as usize * bytes, "{what}: a frame of another tap?");
        assert_eq!(f.lost_before, 0, "{what}: the source lost samples");
    }
    for w in frames.windows(2) {
        assert_eq!(w[1].sequence, w[0].sequence + 1, "{what}: a frame missing after {}", w[0].sequence);
        assert_eq!(w[1].first_sample, w[0].first_sample + u64::from(w[0].count), "{what}: samples missing");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn fast_deliveries_keep_to_their_own_tap_bit_for_bit() {
    dspk_stream::init();
    let data = std::env::temp_dir().join(format!("dspk-device-deliveries-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&data);
    let device = LiveDevice::open(config(data.clone())).unwrap();
    let (tx, rx) = tokio::sync::oneshot::channel();
    tokio::spawn(serve(device.clone(), false, move |l| {
        let _ = tx.send(l.addr);
    }));
    let addr = rx.await.unwrap();
    let authority = Authority::open_or_create(&data.join("authority")).unwrap();
    let enroll = |name: &str, permission| {
        ClientIdentity::from_pem(authority.enroll(name, permission).unwrap().pem.as_bytes()).unwrap()
    };
    let (director, viewer) = (enroll("director", Permission::Control), enroll("viewer", Permission::Read));
    let d = client(addr, &director).await;
    let v = client(addr, &viewer).await;
    d.request_control().await.unwrap();
    // A run needs a chain; a highpass on ephys (its source taps are what is checked here)
    let chain = r#"{"dspk_pipeline": 1, "live": {"source": "ephys", "block_ms": 5},
        "nodes": {"in": {"op": "read"}, "hp": {"op": "iir", "band": "highpass", "cutoff": [20], "mode": "forward"}},
        "edges": [["in", "hp"]]}"#;
    let r = d.configure(chain, false).await.unwrap();
    assert!(r.refusals.is_empty(), "{:?}", r.refusals);

    // One connection: two taps by datagram, one by deadline; another: ephys reliably
    let mut ephys = d.subscribe_with("ephys", &[], DeliveryMode::DeliveryQuicDatagram, 200).await.unwrap();
    let mut emg = d.subscribe_with("emg", &[], DeliveryMode::DeliveryQuicDatagram, 200).await.unwrap();
    let mut ppg = d.subscribe_with("ppg", &[], DeliveryMode::DeliveryMoqDeadline, 200).await.unwrap();
    let mut reliable = v.subscribe("ephys", &[]).await.unwrap();
    d.start(false, "deliveries", "").await.unwrap();

    let (e, m, p, r) = tokio::join!(
        take(&mut ephys, FRAMES),
        take(&mut emg, FRAMES),
        take(&mut ppg, FRAMES),
        take(&mut reliable, FRAMES * 2)
    );
    check(&e, 4, 2, "ephys by datagram");
    check(&m, 2, 4, "emg by datagram");
    check(&p, 2, 2, "ppg by deadline");
    check(&r, 4, 2, "ephys reliably");

    // The same block, by datagram and reliably: the same bytes
    let by_sample: HashMap<u64, &wire::TapFrame> = r.iter().map(|f| (f.first_sample, f)).collect();
    let mut matched = 0;
    for f in &e {
        if let Some(same) = by_sample.get(&f.first_sample) {
            assert_eq!((f.count, &f.data), (same.count, &same.data), "block at sample {}", f.first_sample);
            assert_eq!((f.source_time_ns, f.lost_before), (same.source_time_ns, same.lost_before));
            matched += 1;
        }
    }
    assert!(matched >= FRAMES / 2, "only {matched} blocks seen both ways");

    drop((ephys, emg, ppg, reliable, d, v));
    tokio::task::spawn_blocking(move || device.shutdown("test")).await.unwrap();
    let _ = std::fs::remove_dir_all(&data);
}
