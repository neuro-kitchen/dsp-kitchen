//! A core over a folder, and what it is reached by: itself, its runtime in this process, and the
//! runtime served over QUIC.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use dspk_core::{Core, Plug};
use dspk_ops::base::{MemoryOrder, RecordingSource, SampleFormat};
use dspk_stream::CoreSignal;
use kitchen_client::{Caller, Runtime};
use kitchen_network::auth::Authority;
use kitchen_network::pair::Permission;
use kitchen_server::{Http, ReconnectOptions, Reconnecting, Remote, RemoteOptions, Server, ServerOptions};

/// When a silent connection is lost here.
const IDLE: Duration = Duration::from_secs(1);

pub fn ana() -> Caller {
    Caller::new("ana", "app")
}

/// `source` written as `path`, as raw 32 bit numbers.
pub fn write(source: &dyn RecordingSource, path: &Path) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    dspk::io::write_raw(source, path, SampleFormat::F32, MemoryOrder::TimeMajor, 1.0, 1 << 16, |_, _| {}).unwrap();
}

/// A core served over QUIC, until it is dropped.
pub struct Served {
    pub core: Core,
    authority: Arc<Authority>,
    keys: PathBuf,
    token: String,
    /// Where it is now: another place after [`Self::again`].
    at: Arc<Mutex<RemoteOptions>>,
    serving: Option<tokio::runtime::Runtime>,
}

impl Served {
    /// The core of `folder`, its clients let in by keys kept elsewhere. Blocking, as what is asked
    /// of it.
    pub fn new(folder: &Path, plugs: Vec<Arc<dyn Plug>>) -> Self {
        dspk_stream::init();
        let core = Core::new(folder, plugs).unwrap();
        static SERVED: AtomicUsize = AtomicUsize::new(0);
        let number = SERVED.fetch_add(1, Ordering::Relaxed);
        let keys = std::env::temp_dir().join(format!("dspk-stream-keys-{}-{number}", std::process::id()));
        let _ = std::fs::remove_dir_all(&keys);
        let authority = Arc::new(Authority::open_or_create(&keys).unwrap());
        let (_, token) = authority.enroll_token("ana", Permission::Control).unwrap();
        let (serving, at) = serve(&core, &authority);
        Self { core, authority, keys, token, at: Arc::new(Mutex::new(at)), serving: Some(serving) }
    }

    /// The server ends, with its connections; the core goes on.
    pub fn stop(&mut self) {
        self.serving.take().unwrap().shutdown_background();
    }

    /// Serves the core again, on another port.
    pub fn again(&mut self) {
        let (serving, at) = serve(&self.core, &self.authority);
        *self.at.lock().unwrap() = at;
        self.serving = Some(serving);
    }

    /// A client's connection, which comes back when it was lost.
    pub fn connect(&self) -> Reconnecting {
        let (at, token) = (self.at.clone(), self.token.clone());
        let options = ReconnectOptions {
            first_wait: Duration::from_millis(50),
            longest_wait: Duration::from_millis(200),
            patience: Duration::from_secs(30),
        };
        Reconnecting::with(options, move || {
            let at = at.lock().unwrap().clone();
            Remote::connect_within(&at, &token, Some(Duration::from_secs(3)))
        })
        .unwrap()
    }

    /// The recording at `path` over a connection of its own.
    pub fn over_quic(&self, path: &str) -> CoreSignal {
        self.over(Arc::new(self.connect()), path)
    }

    /// The recording at `path` through the runtime in this process.
    pub fn in_process(&self, path: &str) -> CoreSignal {
        self.over(self.core.local().clone(), path)
    }

    pub fn over(&self, runtime: Arc<dyn Runtime>, path: &str) -> CoreSignal {
        CoreSignal::open(runtime, ana(), path, "").unwrap()
    }
}

impl Drop for Served {
    fn drop(&mut self) {
        if let Some(serving) = self.serving.take() {
            serving.shutdown_background();
        }
        let _ = std::fs::remove_dir_all(&self.keys);
    }
}

fn serve(core: &Core, authority: &Arc<Authority>) -> (tokio::runtime::Runtime, RemoteOptions) {
    let serving = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().unwrap();
    let at = {
        let _inside = serving.enter();
        let options =
            ServerOptions { http: Http::Off, idle_timeout: Some(IDLE), ..ServerOptions::loopback("dsp-kitchen") };
        let server = Server::bind(options, authority.clone(), core.local().clone()).unwrap();
        let certificate_sha256 = server.serve_info().certificate_sha256.clone();
        let at = RemoteOptions { url: server.url("127.0.0.1").unwrap(), certificate_sha256 };
        serving.spawn(server.run());
        at
    };
    (serving, at)
}
