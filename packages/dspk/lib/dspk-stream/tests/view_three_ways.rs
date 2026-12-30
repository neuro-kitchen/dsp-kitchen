//! One view, whoever draws it: the desktop app next to the file (`LocalSignal` and the chain's
//! `ProcessedSignal`), a computer over QUIC (`RemoteSignal`), and a page: what its request is
//! answered with (`engine::answer_view`, called directly by the engine in a browser) and the same
//! request over the WebSocket of `dspk serve --web`. Then through the core: its signals in its own
//! process (`Views::signal`), its runtime API there and over QUIC (`CoreSignal`). All of them are
//! equal, bit for bit.
//!
//! The recording holds whole numbers and the chain's results are multiples of 1/8, so no order of
//! sums (autotuned kernels, another device) can change a bit. Columns fall on the pyramid's
//! buckets, so they are the same whether read from tiles, from a pyramid or reduced on the device.
//!
//! Not covered: the page's own code (wasm, WebTransport), which needs a browser.

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use dspk::view::{Envelope, LocalSignal, MEMORY_BASE, Pyramid, SignalBackend, View};
use dspk_ops::base::{MemoryRecording, RecordingSource};
use dspk_pipeline::Node;
use dspk_pipeline::view::{Made, ProcessedChains, view_plan};
use dspk_stream::engine::{answer_view, warm_view};
use dspk_stream::protocol::{envelope_from_frame, frame_from_envelope, request_from_view, wire};
use dspk_stream::transport::web::{WebServer, WebTls};
use dspk_stream::transport::{Device, OpenRecording, RemoteSignal, ServeOptions, Server, Session, serve_session};
use futures_util::{SinkExt, StreamExt};
use kitchen_network::auth::{Authority, Permission};
use kitchen_network::pair::{WebHello, WebWelcome};
use kitchen_network::tls::{ServerIdentity, ServerTrust, client_config, server_config};
use prost::Message as _;
use tokio_tungstenite::WebSocketStream;
use tokio_tungstenite::tungstenite::Message;

#[path = "views/benchmark.rs"]
mod benchmark;
#[path = "views/core_ways.rs"]
mod core_ways;
#[path = "views/served.rs"]
mod served;

use served::Served;

const NAME: &str = "localhost";
const CHANNELS: usize = 5;
/// 100 buckets of the pyramid in memory.
const SAMPLES: u64 = 100 * MEMORY_BASE;
/// The channels the chain reads; the last one is outside, drawn as stored.
const GROUP: [usize; 4] = [0, 1, 2, 3];
const OPS: [&str; 3] =
    [r#"{"op": "car"}"#, r#"{"op": "median", "width": 5}"#, r#"{"op": "scale", "alpha": 0.5, "beta": 1.0}"#];
/// For a first answer: the kernels compile, a pyramid may still be building.
const WAIT: Duration = Duration::from_secs(120);

fn recording() -> Arc<dyn RecordingSource> {
    let data = (0..CHANNELS * SAMPLES as usize).map(|i| ((i * 7919) % 1013) as f32 - 500.0).collect();
    Arc::new(MemoryRecording::new("rec", data, CHANNELS, 30_000.0).unwrap())
}

/// The views asked: name, view.
fn views() -> Vec<(&'static str, View)> {
    let all: Vec<usize> = (0..CHANNELS).collect();
    let view = |channels: &[usize], start: u64, end: u64, width: usize| View {
        channels: channels.to_vec(),
        start,
        end,
        width,
    };
    vec![
        ("samples", view(&all, 5_003, 5_403, 800)),
        ("one sample per column", view(&all, 12_001, 12_801, 800)),
        ("envelope of the whole file", view(&all, 0, SAMPLES, 50)),
        ("envelope of a part", view(&all, 10 * MEMORY_BASE, 50 * MEMORY_BASE, 40)),
        ("some channels, in another order", view(&[4, 2], 7_000, 7_300, 600)),
        ("envelope of some channels, in another order", view(&[4, 2, 0], 0, SAMPLES, 25)),
        ("samples at the file's start", view(&GROUP, 0, 64, 100)),
        ("samples at the file's end", view(&all, SAMPLES - 257, SAMPLES, 400)),
        ("envelope at the file's end", view(&GROUP, SAMPLES - 8 * MEMORY_BASE, SAMPLES, 8)),
        ("the last sample", view(&[1], SAMPLES - 1, SAMPLES, 10)),
    ]
}

/// The complete answer of `ask` (a pyramid still being built is asked again, as a viewer does).
fn complete(what: &str, mut ask: impl FnMut() -> Envelope) -> Envelope {
    let since = Instant::now();
    loop {
        let envelope = ask();
        if !matches!(envelope, Envelope::Columns { complete: false, .. }) {
            return envelope;
        }
        assert!(since.elapsed() < WAIT, "{what}: never complete");
        std::thread::sleep(Duration::from_millis(20));
    }
}

fn view_of(signal: &dyn SignalBackend, view: &View, what: &str) -> Envelope {
    complete(what, || {
        let mut out = Envelope::Samples(Vec::new());
        signal.view(view, &mut out).unwrap_or_else(|e| panic!("{what}: {e}"));
        out
    })
}

fn request(view: &View, processed: bool) -> wire::ViewRequest {
    let mut request = request_from_view(view).unwrap();
    request.processing = processed.then(|| wire::Processing {
        channels: GROUP.iter().map(|&c| c as u32).collect(),
        ops: OPS.iter().map(|op| op.to_string()).collect(),
    });
    request
}

/// Equal in every bit, or where they first differ (the arrays are too long to print).
fn assert_same(got: &Envelope, want: &Envelope, what: &str) {
    let flat = |e: &Envelope| -> (bool, Vec<u32>) {
        match e {
            Envelope::Samples(v) => (false, v.iter().map(|x| x.to_bits()).collect()),
            Envelope::Columns { values, .. } => (true, values.iter().flatten().map(|x| x.to_bits()).collect()),
        }
    };
    let ((got_columns, got), (want_columns, want)) = (flat(got), flat(want));
    assert_eq!((got_columns, got.len()), (want_columns, want.len()), "{what}: (columns, values)");
    if let Some(i) = (0..got.len()).find(|&i| got[i] != want[i]) {
        panic!("{what}: value {i} is {}, locally {}", f32::from_bits(got[i]), f32::from_bits(want[i]));
    }
}

/// The desktop app's signals of `source`: as stored, and through the chain.
fn local(source: Arc<dyn RecordingSource>, dir: PathBuf) -> (Arc<dyn SignalBackend>, Arc<dyn SignalBackend>) {
    let raw = LocalSignal::open(source.clone(), None).unwrap();
    raw.prepare(0, SAMPLES).unwrap();
    let raw: Arc<dyn SignalBackend> = Arc::new(raw);
    let nodes: Vec<Node> = OPS.iter().map(|op| serde_json::from_str(op).unwrap()).collect();
    let plan = view_plan(&nodes.iter().collect::<Vec<_>>(), GROUP.to_vec(), &dir).unwrap();
    let made = ProcessedChains::new(dir).signal_for_drv("drv", None, raw.clone(), source, "main", &plan).unwrap();
    let Made::Ready(processed) = made else { panic!("a chain without a whitening needs no fit") };
    (raw, processed)
}

/// The core's signals of the recording in `dir`, stored and processed, by each way to it.
struct CoreWays {
    ways: Vec<(&'static str, [Arc<dyn SignalBackend>; 2])>,
    _served: Served,
}

fn through_the_core(source: &dyn RecordingSource, dir: PathBuf) -> CoreWays {
    let path = dir.join("rec.bin");
    served::write(source, &path);
    let served = Served::new(&dir, Vec::new());
    let ops = OPS.map(String::from);
    let steps = kitchen_client::Processing {
        rows: GROUP.iter().map(|&c| c as u32).collect(),
        nodes: ops.iter().map(|op| serde_json::from_str(op).unwrap()).collect(),
    };
    let own = |steps| served.core.views().signal(&path, "", steps).unwrap();
    let own = [own(None), own(Some(&steps))];
    // As the app does with what it draws: the overview is built from here on
    own.iter().for_each(|signal| signal.focus(0));
    let both = |stored: dspk_stream::CoreSignal| -> [Arc<dyn SignalBackend>; 2] {
        let processed = stored.processed(&GROUP, &ops).unwrap();
        [Arc::new(stored), Arc::new(processed)]
    };
    let ways = vec![
        ("the core's own signal", own),
        ("the core's runtime", both(served.in_process("rec.bin"))),
        ("the core over QUIC", both(served.over_quic("rec.bin"))),
    ];
    CoreWays { ways, _served: served }
}

/// What a server has open: its own pyramid and chains.
fn served(source: Arc<dyn RecordingSource>, dir: PathBuf) -> Arc<OpenRecording> {
    let pyramid = Pyramid::in_memory(source.as_ref(), MEMORY_BASE).unwrap();
    assert!(pyramid.fill(source.as_ref(), 0, SAMPLES, 1 << 20, || false).unwrap());
    Arc::new(OpenRecording::new(source, Some(Arc::new(pyramid))).with_processor(Arc::new(ProcessedChains::new(dir))))
}

fn device(recording: Arc<OpenRecording>) -> Arc<Device> {
    Arc::new(Device {
        name: "dspk".into(),
        version: "test".into(),
        files: None,
        recording: Some(recording),
        jobs: None,
        runtime: String::new(),
        options: ServeOptions::default(),
        plugins: Vec::new(),
    })
}

/// `device` served over QUIC, and a client's session with it.
async fn quic(device: Arc<Device>) -> Arc<Session> {
    let tls = server_config(&ServerIdentity::SelfSigned { names: vec![NAME.into()] }).unwrap();
    let server = Server::bind("127.0.0.1:0".parse().unwrap(), tls.config).unwrap();
    let addr = server.local_addr().unwrap();
    tokio::spawn(async move {
        while let Some((connection, peer)) = server.accept().await {
            tokio::spawn(serve_session(connection, peer, device.clone()));
        }
    });
    let config = client_config(&ServerTrust::Certificates(vec![tls.certificate])).unwrap();
    Arc::new(Session::connect(addr, NAME, config).await.unwrap())
}

/// A page's WebSocket: requests under ids it chooses.
struct Page {
    socket: WebSocketStream<tokio::net::TcpStream>,
    id: u32,
}

impl Page {
    /// `device` served to pages, and one that came back with its token.
    async fn open(device: Arc<Device>, authority: Arc<Authority>) -> Self {
        let names = vec![NAME.to_string()];
        let (_, token) = authority.enroll_token("page", Permission::Read).unwrap();
        let any: SocketAddr = "127.0.0.1:0".parse().unwrap();
        let server = WebServer::bind(any, authority, device, names, None, WebTls::Plain).await.unwrap();
        let addr = server.local_addr().unwrap();
        tokio::spawn(server.run());
        let tcp = tokio::net::TcpStream::connect(addr).await.unwrap();
        let (mut socket, _) = tokio_tungstenite::client_async(format!("ws://{addr}/ws"), tcp).await.unwrap();
        let hello = serde_json::to_string(&WebHello::Token { token }).unwrap();
        socket.send(Message::text(hello)).await.unwrap();
        let Message::Text(welcome) = socket.next().await.unwrap().unwrap() else { panic!("a welcome is text") };
        let _: WebWelcome = serde_json::from_str(welcome.as_str()).unwrap();
        Self { socket, id: 0 }
    }

    async fn view(&mut self, request: wire::ViewRequest) -> Envelope {
        self.id += 1;
        let mut frame = self.id.to_be_bytes().to_vec();
        wire::Request { kind: Some(wire::request::Kind::View(request)) }.encode(&mut frame).unwrap();
        self.socket.send(Message::binary(frame)).await.unwrap();
        loop {
            let message = tokio::time::timeout(WAIT, self.socket.next()).await.expect("an answer").unwrap().unwrap();
            let Message::Binary(answer) = message else { continue };
            assert_eq!(answer[..4], self.id.to_be_bytes(), "the answer carries the request's id");
            return match wire::Response::decode(&answer[4..]).unwrap().kind {
                Some(wire::response::Kind::Envelope(frame)) => envelope_from_frame(frame).unwrap(),
                other => panic!("a view answers with an envelope, not {other:?}"),
            };
        }
    }

    async fn complete_view(&mut self, request: &wire::ViewRequest, what: &str) -> Envelope {
        let since = Instant::now();
        loop {
            let envelope = self.view(request.clone()).await;
            if !matches!(envelope, Envelope::Columns { complete: false, .. }) {
                return envelope;
            }
            assert!(since.elapsed() < WAIT, "{what}: never complete");
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_view_is_the_same_locally_over_quic_for_a_page_and_through_the_core() {
    dspk_stream::init();
    let dir = std::env::temp_dir().join(format!("dspk-stream-three-ways-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let source = recording();

    // Each way with its own pyramid and chains: nothing computed by one is read by another
    let engine = served(source.clone(), dir.clone());
    let session = quic(device(served(source.clone(), dir.clone()))).await;
    let remote_raw = RemoteSignal::new(session, tokio::runtime::Handle::current()).unwrap();
    let remote_processed = remote_raw.processed(GROUP.to_vec(), OPS.iter().map(|op| op.to_string()).collect());
    let remote: Arc<[RemoteSignal; 2]> = Arc::new([remote_raw, remote_processed]);
    let authority = Arc::new(Authority::open_or_create(&dir.join("auth")).unwrap());
    let mut page = Page::open(device(served(source.clone(), dir.clone())), authority).await;
    let (raw, processed) = {
        let (source, dir) = (source.clone(), dir.clone());
        tokio::task::spawn_blocking(move || local(source, dir)).await.unwrap()
    };
    let core = {
        let (source, dir) = (source.clone(), dir.join("core"));
        Arc::new(tokio::task::spawn_blocking(move || through_the_core(source.as_ref(), dir)).await.unwrap())
    };

    for (name, view) in views() {
        let mut stored = None;
        for with_ops in [false, true] {
            let what = format!("{name}, {}", if with_ops { "processed" } else { "stored" });
            let asked = request(&view, with_ops);
            if with_ops {
                // As a browser's engine does before it answers
                warm_view(&engine, &asked).await.unwrap();
            }
            // Views block on the device or on the network: off the runtime's threads
            let (want, over_quic, direct, by_core) = {
                let signal = if with_ops { processed.clone() } else { raw.clone() };
                let (engine, remote, core) = (engine.clone(), remote.clone(), core.clone());
                let (view, asked, what) = (view.clone(), asked.clone(), what.clone());
                tokio::task::spawn_blocking(move || {
                    let direct = complete(&what, || {
                        envelope_from_frame(frame_from_envelope(answer_view(&engine, &asked)))
                            .unwrap_or_else(|e| panic!("{what}: {e}"))
                    });
                    let over_quic = view_of(&remote[usize::from(with_ops)], &view, &what);
                    let through = |signals: &[Arc<dyn SignalBackend>; 2]| {
                        view_of(signals[usize::from(with_ops)].as_ref(), &view, &what)
                    };
                    let by_core: Vec<_> = core.ways.iter().map(|(way, signals)| (*way, through(signals))).collect();
                    (view_of(signal.as_ref(), &view, &what), over_quic, direct, by_core)
                })
                .await
                .unwrap()
            };
            assert_same(&over_quic, &want, &format!("{what}, over QUIC"));
            assert_same(&direct, &want, &format!("{what}, answered by the engine"));
            for (way, seen) in &by_core {
                assert_same(seen, &want, &format!("{what}, {way}"));
            }
            assert_same(&page.complete_view(&asked, &what).await, &want, &format!("{what}, for a page"));

            // The stored view against the recording itself; the processed one is not the stored one
            match (&want, &stored) {
                (Envelope::Samples(values), None) => {
                    let mut expected = vec![0.0f32; view.channels.len() * view.samples() as usize];
                    source.read(&view.channels, view.start..view.end, &mut expected).unwrap();
                    assert_eq!(values, &expected, "{what}: the recording's samples");
                }
                (_, Some(stored)) => assert_ne!(&want, stored, "{what}: the chain ran"),
                _ => {}
            }
            stored = Some(want);
        }
    }
    // Its connections end where a thread may wait
    tokio::task::spawn_blocking(move || drop(core)).await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}
