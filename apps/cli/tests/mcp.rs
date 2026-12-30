//! `dspk mcp` as an agent meets it: the protocol's lines (JSON-RPC, one a line) over a pipe in
//! memory, at a folder with a small sorting. No window, no recording and no device. The last tests
//! are of an agent and a client that reach a core another program has.

use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use dspk_cli::commands::mcp::{core, server};
use dspk_cli::commands::net::serve::core_of;
use dspk_stream::transport::web::{WebServer, WebTls};
use dspk_synapse::io::sorting::save_sorting_zarr;
use dspk_synapse::types::{SortedUnit, SortingOutput, WaveformTemplate};
use kitchen_client::{Answer, Caller, Change, Request, Runtime, RuntimeError, Watched};
use kitchen_network::auth::Authority;
use kitchen_network::pair::Permission;
use kitchen_server::{Beside, Remote, RemoteOptions};
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt as _, AsyncWriteExt as _, BufReader, DuplexStream, Lines, ReadHalf, WriteHalf};

const RATE: f64 = 30_000.0;
const SAMPLES: u64 = 30_000;
const SORTING: &str = "results/rec.test.sorting.zarr";

/// Units 0 and 1 on channel 0 (8 and 6 spikes), 2 on channel 1 (5).
fn sorting() -> SortingOutput {
    let unit = |id: usize| {
        let (spikes, after) = [(8, 0), (6, 400), (5, 700)][id];
        let times: Vec<u64> = (1..=spikes).map(|k| k * 1000 + after).collect();
        let (channel, count) = (usize::from(id == 2), times.len());
        // 20 samples of 2 channels, the trough 5 samples in
        let mut mean = vec![0.0f32; 40];
        mean[channel * 20 + 5] = -10.0 - id as f32;
        let template = WaveformTemplate::new(vec![0, 1], 20, mean, vec![0.0; 40]);
        let (amplitudes, places) = (vec![50.0; count], vec![[0.0; 3]; count]);
        SortedUnit::from_spikes(id, channel, times, amplitudes, places, Some(template), RATE, SAMPLES, 1.0)
    };
    SortingOutput::new("test", RATE, SAMPLES, None, (0..3).map(unit).collect(), None)
}

struct Folder(PathBuf);

impl Folder {
    /// A folder with a [`sorting`].
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("dspk_mcp_{name}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("results")).unwrap();
        save_sorting_zarr(&sorting(), &dir.join(SORTING)).unwrap();
        Self(dir)
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// An agent connected to a `dspk mcp` of its own.
struct Agent {
    lines: Lines<BufReader<ReadHalf<DuplexStream>>>,
    write: WriteHalf<DuplexStream>,
    id: u64,
}

impl Agent {
    async fn at(folder: &Path, by: &str) -> Self {
        Self::of(core(folder).unwrap().local().clone(), by).await
    }

    /// One whose `dspk mcp` works on `runtime`.
    async fn of(runtime: Arc<dyn Runtime>, by: &str) -> Self {
        let server = server(runtime, by).unwrap();
        let (near, far) = tokio::io::duplex(1 << 20);
        tokio::spawn(async move {
            let (read, write) = tokio::io::split(far);
            kitchen_mcp::serve_io(server, read, write).await
        });
        let (read, write) = tokio::io::split(near);
        let mut agent = Self { lines: BufReader::new(read).lines(), write, id: 0 };
        let client = json!({ "name": "test", "version": "0" });
        let hello = json!({ "protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": client });
        let told = agent.ask("initialize", hello).await;
        assert_eq!(told["serverInfo"]["name"], "dspk", "{told}");
        agent.send(json!({ "jsonrpc": "2.0", "method": "notifications/initialized" })).await;
        agent
    }

    async fn send(&mut self, message: Value) {
        self.write.write_all(format!("{message}\n").as_bytes()).await.unwrap();
        self.write.flush().await.unwrap();
    }

    async fn ask(&mut self, method: &str, params: Value) -> Value {
        self.id += 1;
        let id = self.id;
        self.send(json!({ "jsonrpc": "2.0", "id": id, "method": method, "params": params })).await;
        loop {
            let line = self.lines.next_line().await.unwrap().expect("the server is there");
            let mut message: Value = serde_json::from_str(&line).unwrap();
            if message["id"] == id {
                assert!(message.get("error").is_none(), "{method}: {message}");
                return message["result"].take();
            }
        }
    }

    /// What the tool `name` answers, or its sentence when it refuses.
    async fn call(&mut self, name: &str, arguments: Value) -> Result<Value, String> {
        let mut answer = self.ask("tools/call", json!({ "name": name, "arguments": arguments })).await;
        if answer["isError"] == true {
            return Err(answer["content"][0]["text"].as_str().unwrap_or_default().into());
        }
        Ok(answer["structuredContent"].take())
    }

    async fn open(&mut self) -> Value {
        self.call("doc_open", json!({ "kind": "curation", "path": SORTING })).await.unwrap()
    }

    /// (unit, spikes) of every row of the unit table.
    async fn units(&mut self, doc: &Value) -> Vec<(u64, u64)> {
        let page = self.call("curation_units", json!({ "doc": doc })).await.unwrap();
        let rows = page["units"].as_array().unwrap().iter();
        rows.map(|r| (r["unit"].as_u64().unwrap(), r["spikes"].as_u64().unwrap())).collect()
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn an_agent_curates_a_sorting_with_no_window_open() {
    let folder = Folder::new("curates");
    let mut agent = Agent::at(&folder.0, "ana").await;
    let sources = agent.call("sources", json!({})).await.unwrap();
    assert_eq!(sources["sources"], json!([{ "path": SORTING, "type": "dspk:sorting", "format": "zarr" }]));

    let opened = agent.open().await;
    let doc = opened["info"]["doc"].clone();
    let three = vec![(0, 8), (1, 6), (2, 5)];
    assert_eq!(agent.units(&doc).await, three);

    let merge = json!({ "doc": doc, "edits": [{ "op": "merge", "units": [0, 1] }] });
    let merged = agent.call("curation_edit", merge.clone()).await.unwrap();
    let unit = merged["made"][0]["unit"].clone();
    assert_eq!(unit, 3, "{merged}");
    let detail = agent.call("curation_unit", json!({ "doc": doc, "unit": unit })).await.unwrap();
    assert_eq!((&detail["row"]["spikes"], &detail["merged_from"]), (&json!(14), &json!([0, 1])), "{detail}");
    // Units that are gone are refused in the curation's words
    let why = agent.call("curation_edit", merge.clone()).await.unwrap_err();
    assert!(why.contains("merged away"), "{why}");

    let undone = agent.call("doc_undo", json!({ "doc": doc })).await.unwrap();
    assert_eq!(undone["info"]["unsaved"], false, "{undone}");
    assert_eq!(agent.units(&doc).await, three);

    let again = agent.call("curation_edit", merge).await.unwrap()["made"][0]["unit"].as_u64().unwrap();
    let saved = agent.call("doc_save", json!({ "doc": doc })).await.unwrap();
    assert_eq!(saved["info"]["unsaved"], false, "{saved}");
    drop(agent);

    // Another agent, another process as far as the file knows
    let mut agent = Agent::at(&folder.0, "ben").await;
    let opened = agent.open().await;
    let edit = &opened["body"]["edits"][0];
    assert_eq!((&edit["by"], &edit["via"], &edit["op"]), (&json!("ana"), &json!("mcp"), &json!("merge")), "{opened}");
    let mut units = agent.units(&opened["info"]["doc"]).await;
    units.sort_unstable();
    assert_eq!(units, [(2, 5), (again, 14)]);
}

/// The stand-in sorter of dspk-electrophysiology's tests, in a folder of its own.
#[cfg(unix)]
struct Fake(PathBuf);

#[cfg(unix)]
impl dspk_electrophysiology::sorting::calls::Programs for Fake {
    fn describe(&self) -> Result<dspk_electrophysiology::sorting::describe::Described, String> {
        let threshold = json!({ "name": "threshold", "flag": "--threshold", "help": "", "default": 6.0 });
        let fake = json!({ "name": "fake", "input": "processed", "parameters": [threshold] });
        let about = json!({ "interface": 1, "version": "1", "sorters": [fake] });
        dspk_electrophysiology::sorting::describe::parse_describe(self.0.join("sorter"), &about)
    }

    fn program(&self, _: &str) -> Option<PathBuf> {
        Some(self.0.join("sorter"))
    }
}

/// From a raw recording to a curated sorting: steps added, the view sorted, the sorting curated and
/// saved, all through the tools. Another folder has the sorter, and the sorting it "finds".
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
async fn an_agent_goes_from_a_recording_to_a_curated_sorting() {
    use dspk_ops::base::{MemoryOrder, MemoryRecording, SampleFormat};

    const SCRIPT: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../packages/synapse/domain/dspk-electrophysiology/tests/fake-sorter.sh"
    );
    let (folder, program) = (Folder::new("sorts"), Folder::new("sorter"));
    std::fs::rename(program.0.join(SORTING), program.0.join("made.sorting.zarr")).unwrap();
    std::fs::remove_dir_all(folder.0.join("results")).unwrap();
    std::os::unix::fs::symlink(SCRIPT, program.0.join("sorter")).unwrap();
    let samples = (0..2 * SAMPLES).map(|i| (i % 97) as f32).collect();
    let signal = MemoryRecording::new("rec", samples, 2, RATE).unwrap();
    let (rec, order) = (folder.0.join("rec.bin"), MemoryOrder::ChannelMajor);
    dspk::io::write_raw(&signal, &rec, SampleFormat::F32, order, 1.0, 10_000, |_, _| {}).unwrap();
    let raw = std::fs::read(&rec).unwrap();
    let synapse = dspk_electrophysiology::plug::Synapse::with_programs(Arc::new(Fake(program.0.clone())));
    let core = dspk_core::Core::new(&folder.0, vec![Arc::new(synapse)]).unwrap();
    let mut agent = Agent::of(core.local().clone(), "ana").await;

    let ops = agent.call("ops", json!({ "search": "iir" })).await.unwrap();
    assert!(ops["ops"].as_array().unwrap().iter().any(|op| op["id"] == "iir"), "{ops}");
    let opened = agent.call("doc_open", json!({ "kind": "session", "path": "." })).await.unwrap();
    let session = opened["info"]["doc"].clone();
    let band = json!({ "low_hz": 300, "high_hz": 6000 });
    let step = json!({ "command": "add_step", "view": "v1", "op": "iir", "params": band });
    let view = json!({ "command": "open_view", "recording": { "path": "rec.bin" } });
    agent.call("session_edit", json!({ "doc": session, "edits": [view, step] })).await.unwrap();
    let wrong = json!({ "command": "set_step", "view": "v1", "step": "iir", "params": { "high_hz": 20000 } });
    let why = agent.call("session_edit", json!({ "doc": session, "edits": [wrong] })).await.unwrap_err();
    assert!(why.contains("below 15000 Hz"), "{why}");

    let sort = json!({ "sorter": "fake", "doc": session, "parameters": { "threshold": 5 }, "device": "cpu" });
    let run = agent.call("sorting_start", sort).await.unwrap()["run"].clone();
    let record = loop {
        let state = agent.call("run_watch", json!({ "run": run })).await.unwrap();
        if state["state"] == "ended" {
            break state["record"].clone();
        }
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    };
    assert_eq!(record["status"], "succeeded", "{record}");
    let sorting = record["metrics"]["sorting"].clone();

    let opened = agent.call("doc_open", json!({ "kind": "curation", "path": sorting })).await.unwrap();
    let curation = opened["info"]["doc"].clone();
    assert_eq!(agent.units(&curation).await, [(0, 8), (1, 6), (2, 5)]);
    let merge = json!({ "doc": curation, "edits": [{ "op": "merge", "units": [0, 1] }] });
    agent.call("curation_edit", merge).await.unwrap();
    for doc in [&curation, &session] {
        agent.call("doc_save", json!({ "doc": doc })).await.unwrap();
    }
    let listed = agent.call("sorting_list", json!({})).await.unwrap();
    let listed = &listed["sortings"][0];
    assert_eq!((&listed["path"], &listed["recording"]), (&sorting, &json!("rec.bin")), "{listed}");
    assert_eq!((&listed["changed"], &listed["curated"]), (&json!({ "threshold": "5" }), &json!(true)), "{listed}");
    assert_eq!(std::fs::read(&rec).unwrap(), raw, "the recording is only read");
}

#[tokio::test(flavor = "multi_thread")]
async fn an_agent_is_kept_to_the_folder() {
    let (folder, other) = (Folder::new("kept"), Folder::new("other"));
    let mut agent = Agent::at(&folder.0, "ana").await;
    let outside = other.0.join(SORTING);
    for path in [outside.to_str().unwrap(), "../x.sorting.zarr", ".dspk/runs"] {
        let why = agent.call("doc_open", json!({ "kind": "curation", "path": path })).await.unwrap_err();
        assert!(why.contains(path), "{why}");
        assert!(agent.call("curation_units", json!({ "path": path })).await.is_err(), "{path}");
    }
    // No recording here: the numbers need none, a view says what is missing
    let doc = agent.open().await["info"]["doc"].clone();
    let views = json!({ "doc": doc, "units": [0], "wanted": ["waveforms"] });
    let why = agent.call("curation_views", views).await.unwrap_err();
    assert!(why.contains("recording"), "{why}");
}

/// The app shares its core; `dspk mcp` started for the folder works on the same documents: what the
/// agent merges the app is told of, with its edits not saved by anybody. Closed, the app is not
/// found any more.
#[tokio::test(flavor = "multi_thread")]
async fn an_agent_joins_the_app_that_has_the_folder_open() {
    let folder = Folder::new("joins");
    let app = core(&folder.0).unwrap();
    let ana = Caller::new("Ana", "app");
    let doc = app.local().open_doc(&ana, "curation", SORTING).unwrap().info.doc;
    let watched = Watched { docs: vec![doc.clone()], ..Default::default() };
    let events = app.local().subscribe(&ana, watched).unwrap();
    events.recv().unwrap();
    assert!(dspk_stream::shared::join(&folder.0).is_none(), "not shared until its user says so");
    let shared = dspk_stream::shared::share(app.local().clone(), &folder.0, "Ana").unwrap();

    let dir = folder.0.clone();
    let joined = tokio::task::spawn_blocking(move || dspk_stream::shared::join(&dir)).await.unwrap().unwrap();
    let mut agent = Agent::of(Arc::new(joined), "agent").await;
    let opened = agent.open().await;
    assert_eq!(opened["info"]["doc"], json!(doc), "the document the app has open");
    let merge = json!({ "doc": doc, "edits": [{ "op": "merge", "units": [0, 1] }] });
    agent.call("curation_edit", merge).await.unwrap();

    let told = tokio::task::spawn_blocking(move || events.recv().unwrap().change).await.unwrap();
    let Change::Doc { info, by, made, .. } = told else { panic!("a document's change: {told:?}") };
    assert_eq!((by.by.as_str(), by.via.as_str(), &made[0]["unit"]), ("Ana", "mcp", &json!(3)));
    assert!(info.unsaved && !folder.0.join(SORTING).join("dspk-curation.json").exists());
    // The app takes the agent's edit back
    app.local().undo_doc(&ana, &doc).unwrap();
    assert_eq!(agent.units(&json!(doc)).await, [(0, 8), (1, 6), (2, 5)]);

    drop(agent);
    drop(shared);
    assert!(!folder.0.join(".dspk/app.json").exists());
    assert!(dspk_stream::shared::join(&folder.0).is_none());
}

/// A server of `core` on the port of its pages: where it is, its certificate, who it lets in.
async fn served(folder: &Path, core: &dspk_core::Core) -> (SocketAddr, Vec<u8>, Arc<Authority>) {
    dspk_stream::init();
    let authority = Arc::new(Authority::open_or_create(&folder.join(".dspk/authority")).unwrap());
    let device = Arc::new(dspk_stream::Device {
        name: "dspk".into(),
        version: "test".into(),
        files: None,
        recording: None,
        jobs: None,
        runtime: String::new(),
        options: Default::default(),
        plugins: Vec::new(),
    });
    let names = vec!["localhost".to_string()];
    let address = "127.0.0.1:0".parse().unwrap();
    let beside = Beside::new("dspk", names.clone(), authority.clone(), core.local().clone(), None);
    let web = WebServer::bind(address, authority.clone(), device, names, None, WebTls::Plain).await.unwrap();
    let web = web.with_runtime(beside);
    let (address, hash) = (web.local_addr().unwrap(), web.serve_info().certificate_sha256.clone());
    tokio::spawn(web.run());
    (address, hash, authority)
}

/// How a client reaches the core of that server.
fn options(address: SocketAddr, certificate_sha256: Vec<u8>) -> RemoteOptions {
    let url = format!("https://{address}{}", kitchen_network::service().runtime_path());
    RemoteOptions { url, certificate_sha256 }
}

/// `dspk serve` answers the runtime API on the port of its pages: a session at its own path, with
/// the tokens and permissions the signal service has; the page's own requests stay as they were.
#[tokio::test(flavor = "multi_thread")]
async fn a_server_answers_its_core_beside_the_signal() {
    use tokio::io::AsyncReadExt as _;

    let folder = Folder::new("serves");
    let core = core(&folder.0).unwrap();
    let (address, hash, authority) = served(&folder.0, &core).await;

    let (_, may) = authority.enroll_token("ben", Permission::Control).unwrap();
    let (_, reads) = authority.enroll_token("cleo", Permission::Read).unwrap();
    let options = options(address, hash);
    let label = || vec![json!({ "op": "label", "units": [2], "label": "SingleUnit" })];
    let called = tokio::task::spawn_blocking(move || {
        let (ben, cleo) = (Remote::connect(&options, &may).unwrap(), Remote::connect(&options, &reads).unwrap());
        let page = Caller::new("page", "page");
        let doc = ben.open_doc(&page, "curation", SORTING).unwrap().info.doc;
        assert!(cleo.apply_edits(&page, &doc, label(), None).is_err(), "cleo may only read");
        ben.apply_edits(&page, &doc, label(), None).unwrap();
        let log: Value = match ben.call(
            &page,
            kitchen_client::Request::AppCall { method: "curation.log".into(), body: json!({ "doc": doc }) },
        ) {
            Ok(kitchen_client::Answer::AppAnswer { body }) => body,
            other => panic!("{other:?}"),
        };
        (cleo.get_doc(&page, &doc).unwrap(), log)
    });
    let (state, log) = called.await.unwrap();
    assert_eq!(state.body["edits"][0]["by"], "ben");
    assert_eq!((&log["ops"][0]["op"], &log["ops"][0]["label"]), (&json!("label"), &json!("good")), "{log}");

    // Over HTTP: a call without a token is refused, the page's file is answered as before
    let ask = async |request: String| {
        let mut tcp = tokio::net::TcpStream::connect(address).await.unwrap();
        tcp.write_all(request.as_bytes()).await.unwrap();
        let mut answer = String::new();
        tcp.read_to_string(&mut answer).await.unwrap();
        answer
    };
    let told = ask(format!("GET /dspk-serve.json HTTP/1.1\r\nhost: {address}\r\nconnection: close\r\n\r\n")).await;
    assert!(told.starts_with("HTTP/1.1 200") && told.contains("certificate_sha256"), "{told}");
    let call = kitchen_server::CALL_PATH;
    let head = format!("POST {call} HTTP/1.1\r\nhost: {address}\r\nconnection: close\r\n");
    let refused = ask(format!("{head}content-type: application/json\r\ncontent-length: 2\r\n\r\n{{}}")).await;
    assert!(refused.starts_with("HTTP/1.1 401"), "{refused}");
}

/// `dspk serve rec.bin --web`: a client reaches the recording and its sortings; with
/// `--share-folder`, the rest of the project too.
#[tokio::test(flavor = "multi_thread")]
async fn a_served_recording_shares_its_folder_only_when_asked() {
    use dspk_ops::base::{MemoryOrder, MemoryRecording, SampleFormat};

    let folder = Folder::new("limited");
    for name in ["rec.bin", "other.bin"] {
        let recording = MemoryRecording::new("rec", vec![1.0; 2000], 2, RATE).unwrap();
        let (path, order) = (folder.0.join(name), MemoryOrder::ChannelMajor);
        dspk::io::write_raw(&recording, &path, SampleFormat::F32, order, 1.0, 1000, |_, _| {}).unwrap();
    }
    // A sorting of the other one, by its name
    let theirs = "results/other.test.sorting.zarr";
    save_sorting_zarr(&sorting(), &folder.0.join(theirs)).unwrap();

    for share_folder in [false, true] {
        let core = core_of(None, Some(&folder.0.join("rec.bin")), share_folder).unwrap();
        let (address, hash, authority) = served(&folder.0, &core).await;
        let (_, may) = authority.enroll_token(if share_folder { "dan" } else { "ben" }, Permission::Control).unwrap();
        let options = options(address, hash);
        let asked = tokio::task::spawn_blocking(move || {
            let (client, page) = (Remote::connect(&options, &may).unwrap(), Caller::new("page", "page"));
            let ask = |request: Request| client.call(&page, request);
            let Answer::Sources { sources } = ask(Request::Sources).unwrap() else { panic!("no sources") };
            let sources: Vec<String> = sources.into_iter().map(|s| s.path).collect();
            let units = |path: &str| {
                let body = json!({ "path": path });
                ask(Request::AppCall { method: "curation.units".into(), body }).map(|_| ())
            };
            let described = ask(Request::SourceDescribe { path: "other.bin".into() }).map(|_| ());
            assert!(client.open_doc(&page, "curation", SORTING).is_ok() && units(SORTING).is_ok());
            // Opened first: its units are answered of an open curation
            let opened = client.open_doc(&page, "curation", theirs).map(|_| ());
            (sources, [described, opened, units(theirs)])
        });
        let (sources, others) = asked.await.unwrap();
        if share_folder {
            assert_eq!(sources, ["other.bin", "rec.bin", theirs, SORTING]);
            assert!(others.iter().all(Result::is_ok), "{others:?}");
        } else {
            assert_eq!(sources, ["rec.bin", SORTING]);
            assert!(others.iter().all(|o| matches!(o, Err(RuntimeError::Forbidden(_)))), "{others:?}");
        }
    }
}
