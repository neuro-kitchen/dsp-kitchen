//! Servers in a browser tab: one, named by a profile only. A page `dspk serve` served talks to
//! that server through its WebSocket (`dspk_stream::web_client`), keeping its token in the
//! browser's storage and asking for a pairing code when it has none. A page that runs alone
//! (GitHub Pages) starts the engine in a worker of its own (`dspk_stream::worker_client`) and
//! talks to it the same way: the files the user picks are its "server's" files. Downloads and
//! jobs are not offered to a page yet.

use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use dspk_stream::web_client::{self, Hello, WebLink};
use dspk_stream::worker_client::{self, WorkerLink};
use dspk_stream::{Link, RemoteSignal};
use kitchen_client::{Answer, Caller, Events, Reply, Request, RuntimeError, Watched};
use kitchen_network::pair::{ServeInfo, WS_PATH, WebWelcome};
use kitchen_web::returning::{ReconnectOptions, ReturningLink};

use crate::data::jobs::{Cancel, JobMessage};
use crate::data::remote::{DEFAULT_SERVER_NAME, ServerProfile, parse_uri, remember, wire};

/// The name of the page's server among the app's servers (`dspk://server/<path>`).
pub const PAGE_SERVER: &str = "server";
/// Where the page keeps its token.
const TOKEN_KEY: &str = "dspk-token";
const NOT_YET: &str = "not offered to a page yet (the desktop app does it)";

/// Where the engine worker's script is, next to the page.
const ENGINE_SCRIPT: &str = "./engine/engine-worker.js";

/// What the page works with: the server that served it, or its own engine worker.
enum PageLink {
    Server(Arc<WebLink>),
    Engine(Arc<WorkerLink>),
}

static LINK: OnceLock<PageLink> = OnceLock::new();

thread_local! {
    /// The page's link to its server's core (documents, an app's calls), beside the signal's; it
    /// connects again by itself. Made and used on the page's main thread. `None`: this server has
    /// no core (a synthetic recording, a folder it may not write).
    static CORE: std::cell::RefCell<Option<Arc<ReturningLink>>> = const { std::cell::RefCell::new(None) };
}

fn core() -> Reply<Arc<ReturningLink>> {
    let link = CORE.with(|c| c.borrow().clone());
    link.ok_or_else(|| RuntimeError::Unsupported("this page's server has no documents".into()))
}

/// Whether the page's server answers the core's calls.
pub fn has_core() -> bool {
    core().is_ok()
}

/// A call to the server's core. One that reads waits while the connection is lost; one that changes
/// something is sent once at most.
pub async fn core_call(caller: Caller, request: Request) -> Reply<Answer> {
    core()?.call_async(&caller, request).await
}

/// A subscription at the server's core, which goes on after a lost connection.
pub async fn core_subscribe(caller: Caller, watch: Watched) -> Reply<Events> {
    core()?.subscribe_async(&caller, watch).await
}

/// Connects to the server's core, with the token the page was let in with.
async fn connect_core(info: Option<&ServeInfo>) {
    let (Some(info), Some(token)) = (info, kitchen_web::sign_in::kept_token()) else { return };
    let path = kitchen_network::service().runtime_path();
    let hello = kitchen_web::page::Hello::Token(token);
    match ReturningLink::connect(info, hello, true, &path, ReconnectOptions::default()).await {
        Ok(link) => CORE.with(|c| *c.borrow_mut() = Some(link)),
        Err(e) => tracing::info!("the server has no documents: {e}"),
    }
}

fn link() -> anyhow::Result<Arc<dyn Link>> {
    match LINK.get() {
        Some(PageLink::Server(l)) => Ok(l.clone()),
        Some(PageLink::Engine(l)) => Ok(l.clone()),
        None => Err(anyhow::anyhow!("the page is not connected to a server or its engine")),
    }
}

async fn request(kind: wire::request::Kind) -> anyhow::Result<wire::response::Kind> {
    Ok(match LINK.get() {
        Some(PageLink::Server(l)) => l.request_async(kind).await?,
        Some(PageLink::Engine(l)) => l.request_async(kind).await?,
        None => anyhow::bail!("the page is not connected to a server or its engine"),
    })
}

/// Hands the browser `bytes` to save as `name` (its download), from a page that has no disk.
pub fn download(name: &str, bytes: &[u8], mime: &str) -> anyhow::Result<()> {
    let js = |e: wasm_bindgen::JsValue| anyhow::anyhow!("{e:?}");
    let document = web_sys::window().and_then(|w| w.document()).ok_or_else(|| anyhow::anyhow!("no document"))?;
    let parts = js_sys::Array::of1(&js_sys::Uint8Array::from(bytes));
    let options = web_sys::BlobPropertyBag::new();
    options.set_type(mime);
    let blob = web_sys::Blob::new_with_u8_array_sequence_and_options(&parts, &options).map_err(js)?;
    let url = web_sys::Url::create_object_url_with_blob(&blob).map_err(js)?;
    let a: web_sys::HtmlAnchorElement = wasm_bindgen::JsCast::dyn_into(document.create_element("a").map_err(js)?)
        .map_err(|_| anyhow::anyhow!("not an anchor"))?;
    a.set_href(&url);
    a.set_download(name);
    a.click();
    let _ = web_sys::Url::revoke_object_url(&url);
    Ok(())
}

/// Whether the page is served by `dspk serve`: its files are the server's, and the server computes.
pub fn served() -> bool {
    matches!(LINK.get(), Some(PageLink::Server(_)))
}

/// Calls `method` of the server's plugin `plugin` with `body`; its reply's bytes.
pub async fn plugin_call(plugin: &str, method: &str, body: Vec<u8>) -> anyhow::Result<Vec<u8>> {
    let call = wire::PluginCall { plugin: plugin.into(), method: method.into(), body };
    match request(wire::request::Kind::Plugin(call)).await? {
        wire::response::Kind::Plugin(reply) => Ok(reply.body),
        wire::response::Kind::Error(e) => anyhow::bail!("{e}"),
        _ => anyhow::bail!("unexpected answer to a plugin call"),
    }
}

/// Where this page's processing happens, for the device line (a page computes nothing itself).
pub fn processing_label() -> Option<String> {
    Some(match LINK.get() {
        Some(PageLink::Server(l)) => {
            let w = l.welcome();
            let runtime = if w.runtime.is_empty() { String::new() } else { format!(" ({})", w.runtime) };
            format!("Processing on the server {}{runtime}", w.server_name)
        }
        Some(PageLink::Engine(l)) if l.compute_unavailable().is_empty() => {
            "Processing on this browser's GPU (WebGPU)".into()
        }
        Some(PageLink::Engine(l)) => format!("Views only: {}", l.compute_unavailable()),
        None => "Not connected: no processing yet".into(),
    })
}

/// Whether the page runs alone, with its engine worker (no server).
pub fn runs_alone() -> bool {
    matches!(LINK.get(), Some(PageLink::Engine(_)))
}

/// Starts the engine worker for a page no server served. Returns why ops cannot run here ("" when
/// they can: the browser gave the engine WebGPU).
pub async fn start_engine() -> anyhow::Result<String> {
    if let Some(PageLink::Engine(l)) = LINK.get() {
        return Ok(l.compute_unavailable().to_string());
    }
    let engine = worker_client::start(ENGINE_SCRIPT).await?;
    let why = engine.compute_unavailable().to_string();
    let _ = LINK.set(PageLink::Engine(engine));
    Ok(why)
}

/// Whether the page knows where its recordings come from yet (its server answered, or its engine
/// started): until then the start screen draws nothing, rather than a server's Open dialog that
/// a page running alone would replace a moment later.
pub fn connected() -> bool {
    LINK.get().is_some()
}

/// **Open…** in a page on its own: asks for a folder (the browser's folder chooser, the only one
/// that lets a page read the files around a recording: a `.bin`'s `.meta`, a `.zarr`'s inside, a
/// project's recordings; the browser asks once to let the page read it), hands every file to the
/// engine worker with its path, and returns the recordings among them by path (only the
/// project's, when the folder holds a project file) and, when there is none, what was picked
/// instead. A dialog closed without a choice fires no event: the page simply waits for the next.
pub async fn pick_files() -> anyhow::Result<(Vec<String>, Option<String>)> {
    let folder = true;
    let js = |e: wasm_bindgen::JsValue| anyhow::anyhow!("{e:?}");
    // Each picked file with its path "<folder picked>/<path inside>" (or its name alone)
    let picked: Vec<(String, web_sys::File)> = match folder.then(folder_picker).flatten() {
        // The loader's folder picker (File System Access API: "Let site view files?")
        Some(pick) => {
            let promise: js_sys::Promise =
                wasm_bindgen::JsCast::dyn_into(pick.call0(&wasm_bindgen::JsValue::NULL).map_err(js)?)
                    .map_err(|_| anyhow::anyhow!("the folder picker gave no promise"))?;
            let entries = wasm_bindgen_futures::JsFuture::from(promise).await.map_err(js)?;
            if entries.is_null() {
                return Ok((Vec::new(), None));
            }
            js_sys::Array::from(&entries)
                .iter()
                .filter_map(|e| {
                    let path = js_sys::Reflect::get(&e, &"path".into()).ok()?.as_string()?;
                    let file =
                        wasm_bindgen::JsCast::dyn_into::<web_sys::File>(js_sys::Reflect::get(&e, &"file".into()).ok()?)
                            .ok()?;
                    Some((path, file))
                })
                .collect()
        }
        None => input_files(folder).await?,
    };
    take_with_project(picked).await
}

/// [`take_files`], then a project file at the folder's top narrows the recordings to the one it
/// opens ([`crate::data::opening::project_choice`]).
async fn take_with_project(picked: Vec<(String, web_sys::File)>) -> anyhow::Result<(Vec<String>, Option<String>)> {
    use crate::data::opening::{is_project_file, project_choice};
    let project = picked.iter().find_map(|(relative, file)| {
        let inside = relative.split_once('/').map_or(relative.as_str(), |(_, inside)| inside);
        is_project_file(inside).then(|| file.clone())
    });
    let (recordings, note) = take_files(picked)?;
    if recordings.len() > 1
        && let Some(file) = project
        && let Ok(text) = wasm_bindgen_futures::JsFuture::from(file.text()).await
        && let Some(chosen) = text.as_string().and_then(|t| project_choice(&t, &recordings))
    {
        return Ok((vec![chosen], note));
    }
    Ok((recordings, note))
}

/// Files dropped on the page (a recording's `.zarr`, a `.wav`, a `.bin` with its `.meta`, or a
/// project's place): the same as picking them, with no dialog and no prompt.
pub async fn take_dropped(dropped: Vec<(String, web_sys::File)>) -> anyhow::Result<(Vec<String>, Option<String>)> {
    take_with_project(dropped).await
}

/// What the loader hands over when something is dropped on the page: each drop's files with
/// their paths. The loader's drop handler is installed by the first call.
pub fn drops() -> futures_channel::mpsc::UnboundedReceiver<Vec<(String, web_sys::File)>> {
    let (tx, rx) = futures_channel::mpsc::unbounded();
    let handler = wasm_bindgen::closure::Closure::<dyn FnMut(wasm_bindgen::JsValue)>::new(
        move |entries: wasm_bindgen::JsValue| {
            let _ = tx.unbounded_send(entries_of(&entries));
        },
    );
    // kitchen-web's `files.js` (loaded by the start page) calls `kitchenFiles.onDrop`
    if let Some(files) = kitchen_files() {
        let _ = js_sys::Reflect::set(&files, &"onDrop".into(), handler.as_ref());
    }
    // The page's for its whole life
    handler.forget();
    rx
}

/// `[{path, file}]` from the loader, as (path, file).
fn entries_of(entries: &wasm_bindgen::JsValue) -> Vec<(String, web_sys::File)> {
    js_sys::Array::from(entries)
        .iter()
        .filter_map(|e| {
            let path = js_sys::Reflect::get(&e, &"path".into()).ok()?.as_string()?;
            let file =
                wasm_bindgen::JsCast::dyn_into::<web_sys::File>(js_sys::Reflect::get(&e, &"file".into()).ok()?).ok()?;
            Some((path, file))
        })
        .collect()
}

/// Hands `picked` to the engine worker and finds the recordings among them.
fn take_files(picked: Vec<(String, web_sys::File)>) -> anyhow::Result<(Vec<String>, Option<String>)> {
    let Some(PageLink::Engine(engine)) = LINK.get() else { anyhow::bail!("opening files needs the page's engine") };
    let js = |e: wasm_bindgen::JsValue| anyhow::anyhow!("{e:?}");
    let (files, mut paths) = (js_sys::Array::new(), Vec::new());
    for (relative, file) in picked {
        // "<folder>/<path>": the folder's own name is left out, unless the folder picked is a
        // Zarr recording itself (then it is the recording's name)
        let path = match relative.split_once('/') {
            Some((top, _)) if top.to_ascii_lowercase().ends_with(".zarr") => relative.clone(),
            Some((_, inside)) if !inside.is_empty() => inside.to_string(),
            _ => file.name(),
        };
        let entry = js_sys::Object::new();
        js_sys::Reflect::set(&entry, &"path".into(), &path.clone().into()).map_err(js)?;
        js_sys::Reflect::set(&entry, &"file".into(), &file).map_err(js)?;
        files.push(&entry);
        paths.push(path);
    }
    engine.set_files(files)?;
    let mut recordings: Vec<String> = paths
        .iter()
        .filter(|p| {
            p.to_ascii_lowercase().ends_with(".bin") && paths.contains(&p[..p.len() - 4].to_string().add_meta())
        })
        .cloned()
        .collect();
    // WAV files: their header says the layout
    recordings.extend(paths.iter().filter(|p| p.to_ascii_lowercase().ends_with(".wav")).cloned());
    // Zarr recordings: dspk's (a `.zarr` folder with a `/traces` array) and NWB's (an
    // `/acquisition` group: the engine opens its largest continuous series)
    for p in &paths {
        if let Some(folder) = p.strip_suffix("/traces/zarr.json").filter(|f| f.to_ascii_lowercase().ends_with(".zarr"))
        {
            recordings.push(folder.to_string());
        }
        if let Some(folder) = p.strip_suffix("/zarr.json").filter(|f| f.to_ascii_lowercase().ends_with(".zarr")) {
            let acquisition = format!("{folder}/acquisition/");
            if paths.iter().any(|q| q.starts_with(&acquisition)) {
                recordings.push(folder.to_string());
            }
        }
    }
    recordings.sort();
    recordings.dedup();
    let note = recordings.is_empty().then(|| not_a_recording(&paths));
    Ok((recordings, note))
}

/// Asks for a folder and reads every file in it into memory (awaited, one by one): what a
/// browser page does with a small folder it computes on (a `.sorting.zarr`). The folder's name,
/// and each file by its path inside it; `None` when the dialog was closed.
pub async fn pick_folder_bytes(
    keep: fn(root: &str, path: &str) -> bool,
) -> anyhow::Result<Option<(String, Vec<(String, Vec<u8>)>)>> {
    let js = |e: wasm_bindgen::JsValue| anyhow::anyhow!("{e:?}");
    let picked: Vec<(String, web_sys::File)> = match folder_picker() {
        Some(pick) => {
            let promise: js_sys::Promise =
                wasm_bindgen::JsCast::dyn_into(pick.call0(&wasm_bindgen::JsValue::NULL).map_err(js)?)
                    .map_err(|_| anyhow::anyhow!("the folder picker gave no promise"))?;
            let entries = wasm_bindgen_futures::JsFuture::from(promise).await.map_err(js)?;
            if entries.is_null() {
                return Ok(None);
            }
            js_sys::Array::from(&entries)
                .iter()
                .filter_map(|e| {
                    let path = js_sys::Reflect::get(&e, &"path".into()).ok()?.as_string()?;
                    let file =
                        wasm_bindgen::JsCast::dyn_into::<web_sys::File>(js_sys::Reflect::get(&e, &"file".into()).ok()?)
                            .ok()?;
                    Some((path, file))
                })
                .collect()
        }
        None => input_files(true).await?,
    };
    let Some(root) = picked.first().and_then(|(p, _)| p.split('/').next()).map(str::to_string) else { return Ok(None) };
    let mut files = Vec::with_capacity(picked.len());
    for (path, file) in picked {
        let inside = path.split_once('/').map_or(path.clone(), |(_, rest)| rest.to_string());
        if !keep(&root, &inside) {
            continue;
        }
        let buffer = wasm_bindgen_futures::JsFuture::from(file.array_buffer()).await.map_err(js)?;
        files.push((inside, js_sys::Uint8Array::new(&buffer).to_vec()));
    }
    Ok(Some((root, files)))
}

/// Why none of `paths` is a recording here: the folders dspk writes next to a recording (its
/// derived store, epochs, a sorting), NWB, or nothing it reads.
fn not_a_recording(paths: &[String]) -> String {
    let folder = |suffix: &str| {
        paths.iter().find_map(|p| {
            let top = p.split('/').next().unwrap_or(p);
            top.to_ascii_lowercase().ends_with(suffix).then(|| top.to_string())
        })
    };
    if let Some(f) = folder(".dspk.zarr") {
        return format!(
            "{f} holds a recording's epochs and events, not the recording: open the folder that holds the recording"
        );
    }
    if let Some(f) = folder(".sorting.zarr") {
        return format!("{f} is a sorting: sortings open in the desktop app or the container for now");
    }
    if let Some(f) = folder(".nwb.zarr") {
        return format!("{f} has no continuous recording in /acquisition");
    }
    if let Some(f) = paths.iter().find(|p| p.to_ascii_lowercase().ends_with(".nwb")) {
        return format!(
            "{f} is NWB in HDF5: in a browser, NWB opens as Zarr (.nwb.zarr); the desktop app and the container open both"
        );
    }
    if paths.iter().any(|p| p.to_ascii_lowercase().ends_with(".bin")) {
        return "A .bin needs its .meta (dspk's JSON layout) beside it".to_string();
    }
    format!("No recording among the {} files (a .zarr, an .nwb.zarr, a .wav, or a .bin with its .meta)", paths.len())
}

/// kitchen-web's page files (`window.kitchenFiles`, from `files.js`).
fn kitchen_files() -> Option<wasm_bindgen::JsValue> {
    let window = web_sys::window()?;
    js_sys::Reflect::get(&window, &"kitchenFiles".into()).ok().filter(|f| f.is_object())
}

/// kitchen's folder picker (`kitchenFiles.pickFolder`), where the browser has the File System
/// Access API (elsewhere the page's own file input, below).
fn folder_picker() -> Option<js_sys::Function> {
    let window = web_sys::window()?;
    let access = js_sys::Reflect::get(&window, &"showDirectoryPicker".into()).ok().is_some_and(|f| f.is_function());
    if !access {
        return None;
    }
    let pick = js_sys::Reflect::get(&kitchen_files()?, &"pickFolder".into()).ok()?;
    wasm_bindgen::JsCast::dyn_into::<js_sys::Function>(pick).ok()
}

/// Files picked with the page's file input (every browser): a folder (`webkitdirectory`, the
/// browser says "upload", though nothing leaves the computer) or files. Each with its path
/// "<folder>/<path inside>" for a folder, else its name. A dialog closed without a choice fires no
/// event: the page waits for the next one.
async fn input_files(folder: bool) -> anyhow::Result<Vec<(String, web_sys::File)>> {
    let document = web_sys::window().and_then(|w| w.document()).ok_or_else(|| anyhow::anyhow!("no document"))?;
    let js = |e: wasm_bindgen::JsValue| anyhow::anyhow!("{e:?}");
    let input: web_sys::HtmlInputElement =
        wasm_bindgen::JsCast::dyn_into(document.create_element("input").map_err(js)?)
            .map_err(|_| anyhow::anyhow!("not an input"))?;
    input.set_type("file");
    input.set_multiple(true);
    if folder {
        input.set_attribute("webkitdirectory", "").map_err(js)?;
    } else {
        input.set_accept(".wav,.bin,.meta,.nwb");
    }
    let (tx, rx) = futures_channel::oneshot::channel::<()>();
    let tx = std::cell::RefCell::new(Some(tx));
    let changed = wasm_bindgen::closure::Closure::<dyn FnMut()>::new(move || {
        if let Some(tx) = tx.borrow_mut().take() {
            let _ = tx.send(());
        }
    });
    input.set_onchange(Some(wasm_bindgen::JsCast::unchecked_ref(changed.as_ref())));
    input.click();
    let _ = rx.await;
    drop(changed);
    let Some(list) = input.files() else { return Ok(Vec::new()) };
    Ok((0..list.length())
        .filter_map(|i| list.get(i))
        .map(|file| {
            let relative = js_sys::Reflect::get(&file, &"webkitRelativePath".into())
                .ok()
                .and_then(|v| v.as_string())
                .filter(|r| !r.is_empty())
                .unwrap_or_else(|| file.name());
            (relative, file)
        })
        .collect())
}

trait AddMeta {
    fn add_meta(self) -> String;
}

impl AddMeta for String {
    fn add_meta(mut self) -> String {
        self.push_str(".meta");
        self
    }
}

fn storage() -> Option<web_sys::Storage> {
    web_sys::window()?.local_storage().ok()?
}

/// What the loader found: `true` unless it asked and the host said it is not `dspk serve`.
fn served_by_dspk() -> bool {
    let flag = web_sys::window()
        .and_then(|w| js_sys::Reflect::get(&w, &"dspkWeb".into()).ok())
        .and_then(|web| js_sys::Reflect::get(&web, &"server".into()).ok())
        .and_then(|s| s.as_bool());
    flag != Some(false)
}

/// `ws://` or `wss://` to the page's own host; `None` when the page was not served over HTTP(S).
fn socket_url() -> Option<String> {
    let location = web_sys::window()?.location();
    let scheme = match location.protocol().ok()?.as_str() {
        "https:" => "wss",
        "http:" => "ws",
        _ => return None,
    };
    Some(format!("{scheme}://{}{WS_PATH}", location.host().ok().unwrap_or_default()))
}

/// Connects the page to the server that served it (once, on the main thread, after the window
/// is open): with the token kept from an earlier visit, else with a pairing code the user types.
/// A page no `dspk serve` served (a plain file server, GitHub Pages) has no server: `Ok(None)`.
pub async fn connect_page() -> anyhow::Result<Option<WebWelcome>> {
    match LINK.get() {
        Some(PageLink::Server(l)) => return Ok(Some(l.welcome().clone())),
        Some(PageLink::Engine(_)) => return Ok(None),
        None => {}
    }
    // The loader asked the host whether `dspk serve` sent the page (`window.dspkWeb.server`); a
    // plain file server or GitHub Pages did not: no socket, no pairing code
    if !served_by_dspk() {
        return Ok(None);
    }
    let Some(url) = socket_url() else { return Ok(None) };
    // Where the server's WebTransport is, and its certificate's hash (dspk-serve.json)
    let serve_info = fetch_serve_info().await;
    // A pairing link (`…/#pair=<code>`, from `dspk clients pair`): its code, taken out of the
    // address bar at once (kitchen-web's sign-in)
    let mut why = None;
    if let Some(code) = kitchen_web::sign_in::link_code() {
        let hello = Hello::Code { code, name: kitchen_web::sign_in::browser_name() };
        match web_client::connect_best(&url, serve_info.as_ref(), hello).await {
            Ok((link, token)) => {
                if let Some(token) = token {
                    kitchen_web::sign_in::keep_token(&token);
                }
                return Ok(Some(keep(link, serve_info.as_ref()).await));
            }
            Err(e) => why = Some(format!("the link's code did not work ({e})")),
        }
    }
    let kept = storage().and_then(|s| s.get_item(TOKEN_KEY).ok().flatten()).filter(|t| !t.is_empty());
    if let Some(token) = kept {
        match web_client::connect_best(&url, serve_info.as_ref(), Hello::Token(token)).await {
            Ok((link, _)) => return Ok(Some(keep(link, serve_info.as_ref()).await)),
            Err(_) => {
                if let Some(s) = storage() {
                    let _ = s.remove_item(TOKEN_KEY);
                }
            }
        }
    }
    // Nothing answers the socket: a plain file server, not an error
    let probe = web_client::connect(&url, Hello::Token(String::new())).await;
    if matches!(&probe, Err(dspk_stream::StreamError::Protocol(m)) if m.starts_with(web_client::UNREACHED)) {
        return Ok(None);
    }
    // Asked until a code works (kitchen-web's `prompt()`; told why the last one did not)
    let mut ask = kitchen_web::sign_in::ask_with_prompt();
    loop {
        let Some(code) = ask(why.take()).await else {
            anyhow::bail!("no pairing code was given: reload the page to try again");
        };
        // A name of its own: the server knows each paired browser by name
        let hello = Hello::Code { code: code.trim().to_string(), name: kitchen_web::sign_in::browser_name() };
        match web_client::connect_best(&url, serve_info.as_ref(), hello).await {
            Ok((link, token)) => {
                if let Some(token) = token {
                    kitchen_web::sign_in::keep_token(&token);
                }
                return Ok(Some(keep(link, serve_info.as_ref()).await));
            }
            Err(e) => why = Some(e.to_string()),
        }
    }
}

async fn keep(link: Arc<WebLink>, info: Option<&ServeInfo>) -> WebWelcome {
    let welcome = link.welcome().clone();
    connect_core(info).await;
    let _ = LINK.set(PageLink::Server(link));
    welcome
}

/// The page's server (or its engine) as a profile, so the screens that list servers show it.
pub fn page_profile() -> ServerProfile {
    let address = if runs_alone() { "this browser" } else { "this page's server" };
    ServerProfile {
        name: PAGE_SERVER.into(),
        address: address.into(),
        server_name: DEFAULT_SERVER_NAME.into(),
        identity: PathBuf::new(),
    }
}

/// Where the functions below run in a browser: on the page's own executor, when awaited.
pub struct PageRuntime;
/// A task of [`PageRuntime::spawn`]: awaiting it runs it (it never fails to join; the error type
/// matches a tokio task's, so callers are the same on both targets).
pub struct Task<T>(std::pin::Pin<Box<dyn std::future::Future<Output = T>>>);

impl PageRuntime {
    pub fn spawn<F: std::future::Future + 'static>(&self, future: F) -> Task<F::Output> {
        Task(Box::pin(future))
    }
}

impl<T> std::future::Future for Task<T> {
    type Output = Result<T, String>;
    fn poll(mut self: std::pin::Pin<&mut Self>, cx: &mut std::task::Context<'_>) -> std::task::Poll<Self::Output> {
        self.0.as_mut().poll(cx).map(Ok)
    }
}

pub fn runtime() -> &'static PageRuntime {
    &PageRuntime
}

/// Opens the `dspk://` recording `path` on the page's server (from a worker: it waits). The page
/// has one connection, so one recording of the server is open at a time.
pub fn open_uri(path: &Path) -> anyhow::Result<Arc<RemoteSignal>> {
    open_uri_source(path, None)
}

/// [`open_uri`] of source `source` of the file (`None`: its default): kept open beside the
/// others on the page's connection (each view names the one it reads).
pub fn open_uri_source(path: &Path, source: Option<&str>) -> anyhow::Result<Arc<RemoteSignal>> {
    let (_, remote) = parse_uri(path).ok_or_else(|| anyhow::anyhow!("{} is not a dspk:// path", path.display()))?;
    // The engine's own words for a page on its own (it is not a server)
    let signal = Arc::new(RemoteSignal::open_source(link()?, &remote, source).map_err(|e| {
        if runs_alone() { anyhow::anyhow!("this browser's engine: {}", e.reason()) } else { anyhow::Error::from(e) }
    })?);
    remember(&signal);
    Ok(signal)
}

pub async fn test(_profile: ServerProfile) -> anyhow::Result<wire::ServerInfo> {
    match LINK.get() {
        Some(PageLink::Server(l)) => {
            let w = l.welcome().clone();
            Ok(wire::ServerInfo {
                server_name: w.server_name,
                server_version: w.server_version,
                peer_name: w.peer_name,
                has_files: w.has_files,
                ..Default::default()
            })
        }
        Some(PageLink::Engine(_)) => {
            Ok(wire::ServerInfo { server_name: "this browser".into(), has_files: true, ..Default::default() })
        }
        None => anyhow::bail!("the page is not connected to a server or its engine"),
    }
}

pub async fn list(_profile: ServerProfile, dir: String) -> anyhow::Result<wire::FileList> {
    match request(wire::request::Kind::ListFiles(wire::ListFiles { dir })).await? {
        wire::response::Kind::Files(list) => Ok(list),
        _ => anyhow::bail!("the server answered something else than a file list"),
    }
}

pub async fn fetch(_profile: ServerProfile, _path: String, _results: PathBuf) -> anyhow::Result<PathBuf> {
    anyhow::bail!(NOT_YET)
}

/// Writes `spec`'s output on the page's server (`dspk serve`'s `pipeline` plugin): `output` is the
/// new file (a `dspk://` path of the server, or one under its data root), and the text of each script node goes along (the
/// page keeps its scripts in the browser's storage). The server answers once the file is written;
/// cancelling stops waiting for it, not the server's run.
pub fn write_on_server(
    mut spec: dspk_pipeline::PipelineSpec,
    output: PathBuf,
    send: impl Fn(JobMessage) + Send + Sync + 'static,
) -> Cancel {
    let cancel = Cancel::default();
    let kept: std::collections::BTreeMap<String, String> =
        crate::platform::kept_scripts().into_iter().map(|(p, text)| (p.to_string_lossy().into_owned(), text)).collect();
    let scripts: std::collections::BTreeMap<String, String> = spec
        .nodes
        .values()
        .filter_map(|n| match n {
            dspk_pipeline::Node::Script { path, .. } => {
                let key = path.to_string_lossy().into_owned();
                kept.get(&key).map(|text| (key, text.clone()))
            }
            _ => None,
        })
        .collect();
    // The server's files by their path under its root (a page names them `dspk://<server>/<path>`)
    let on_server = |p: &Path| parse_uri(p).map_or_else(|| p.to_string_lossy().into_owned(), |(_, rel)| rel);
    for node in spec.nodes.values_mut() {
        match node {
            dspk_pipeline::Node::Read { path: Some(p), .. } | dspk_pipeline::Node::Remap { path: Some(p), .. } => {
                *p = PathBuf::from(on_server(p));
            }
            _ => {}
        }
    }
    let name = on_server(&output);
    let body = serde_json::to_vec(&serde_json::json!({ "spec": spec, "output": name, "scripts": scripts }));
    let c = cancel.clone();
    wasm_bindgen_futures::spawn_local(async move {
        send(JobMessage::Progress(format!("Writing {name} on the server"), None));
        let outcome = async { plugin_call("pipeline", "write", body?).await }.await;
        if c.cancelled() {
            return send(JobMessage::Failed("Cancelled (the server may still finish the file)".into()));
        }
        send(match outcome {
            Ok(_) => JobMessage::Done(output),
            Err(e) => JobMessage::Failed(format!("Write failed: {e}")),
        });
    });
    cancel
}

/// A sort on the page's server: configured, started and followed (its status every second) as
/// the desktop does; the result stays on the server (`Done` with its path under the data root,
/// which the page reads from there: it has no disk to fetch it to).
pub fn remote_sort(
    profile: ServerProfile,
    job: wire::Configure,
    _results: PathBuf,
    send: impl Fn(JobMessage) + Send + Sync + 'static,
) -> Cancel {
    let cancel = Cancel::default();
    let c = cancel.clone();
    wasm_bindgen_futures::spawn_local(async move {
        let status_of = |kind: wire::request::Kind| async move {
            match request(kind).await? {
                wire::response::Kind::Status(s) => anyhow::Ok(s),
                _ => anyhow::bail!("the server answered something else than a job status"),
            }
        };
        let outcome = async {
            let configured = status_of(wire::request::Kind::Configure(job)).await?;
            status_of(wire::request::Kind::Start(wire::Start {})).await?;
            send(JobMessage::Progress(format!("{} on {}", configured.job, profile.name), None));
            let mut stop_sent = false;
            let status = loop {
                sleep_ms(1000).await;
                if c.cancelled() && !stop_sent {
                    let _ = status_of(wire::request::Kind::Stop(wire::Stop {})).await;
                    stop_sent = true;
                }
                let s = status_of(wire::request::Kind::Status(wire::GetStatus {})).await?;
                if s.state != wire::DeviceState::Running as i32 {
                    break s;
                }
                let fraction = (s.total > 0).then(|| s.done as f32 / s.total as f32);
                let step = if s.steps > 0 { format!("[{}/{}] ", s.step, s.steps) } else { String::new() };
                send(JobMessage::Progress(
                    format!(
                        "{} on {}: {step}{} {}/{} {}",
                        configured.job, profile.name, s.stage, s.done, s.total, s.unit
                    ),
                    fraction,
                ));
            };
            if status.state == wire::DeviceState::Error as i32 {
                anyhow::bail!("the sort failed on {}: {}", profile.name, status.message);
            }
            if c.cancelled() {
                anyhow::bail!("stopped");
            }
            anyhow::Ok(PathBuf::from(status.output))
        };
        send(match outcome.await {
            Ok(path) => JobMessage::Done(path),
            Err(e) => JobMessage::Failed(format!("{e:#}")),
        });
    });
    cancel
}

/// Waits `ms` milliseconds without blocking the page (a timer).
async fn sleep_ms(ms: i32) {
    let promise = js_sys::Promise::new(&mut |resolve, _| {
        if let Some(w) = web_sys::window() {
            let _ = w.set_timeout_with_callback_and_timeout_and_arguments_0(&resolve, ms);
        }
    });
    let _ = wasm_bindgen_futures::JsFuture::from(promise).await;
}

/// What `dspk serve` says about itself (`dspk-serve.json` next to the page), if anything.
async fn fetch_serve_info() -> Option<kitchen_network::pair::ServeInfo> {
    let window = web_sys::window()?;
    let response = wasm_bindgen_futures::JsFuture::from(window.fetch_with_str("./dspk-serve.json")).await.ok()?;
    let response: web_sys::Response = wasm_bindgen::JsCast::dyn_into(response).ok()?;
    let text = wasm_bindgen_futures::JsFuture::from(response.text().ok()?).await.ok()?.as_string()?;
    serde_json::from_str(&text).ok()
}
