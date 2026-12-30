//! The runtime of an open app, for the other programs of the same user that work on the same
//! folder: `dspk mcp` started there joins the app's documents instead of making its own, so an
//! agent's edit shows in the app as it is made.
//!
//! The app serves its runtime on the loopback address ([`share`]), when its user turned that on,
//! and says where in a file in the folder's `.dspk/` that only this user can read: the address, the
//! certificate's hash and a token. The file goes when the sharing ends. [`join`] reads it.
//!
//! Nothing is reachable from another computer, and a program that cannot read the file is not let
//! in. Whoever joins may name what is in the folder, as any client may
//! ([`kitchen_client::for_clients`]).

use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use kitchen_client::Runtime;
use kitchen_network::auth::Authority;
use kitchen_network::pair::Permission;
use kitchen_server::{
    Http, ReconnectOptions, Reconnecting, Remote, RemoteOptions, Server, ServerError, ServerOptions, ServerResult,
};
use serde::{Deserialize, Serialize};

/// The file's name in `.dspk/`.
pub const SHARED_FILE: &str = "app.json";

/// How long a joining program waits for the app: one that ended without its goodbye left the file.
const ANSWERS: Duration = Duration::from_secs(3);

/// Where the app is, and how it lets one in.
#[derive(Clone, Serialize, Deserialize)]
struct Place {
    /// The session's URL.
    url: String,
    /// The SHA-256 of its certificate.
    certificate_sha256: Vec<u8>,
    token: String,
    /// The app's process.
    pid: u32,
}

/// Where the app that has `folder` open says it is.
fn file_of(folder: &Path) -> PathBuf {
    folder.join(".dspk").join(SHARED_FILE)
}

impl Place {
    fn read(folder: &Path) -> Option<Self> {
        serde_json::from_slice(&std::fs::read(file_of(folder)).ok()?).ok()
    }

    /// Written whole, readable by this user only from its first byte.
    fn write(&self, folder: &Path) -> std::io::Result<()> {
        let file = file_of(folder);
        std::fs::create_dir_all(file.parent().unwrap_or(folder))?;
        let part = file.with_extension(format!("{}.part", self.pid));
        let _ = std::fs::remove_file(&part);
        let mut options = std::fs::OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
        let written = options.open(&part).and_then(|mut f| f.write_all(&serde_json::to_vec(self)?));
        written.and_then(|()| std::fs::rename(&part, &file)).inspect_err(|_| {
            let _ = std::fs::remove_file(&part);
        })
    }
}

/// An app's runtime shared, until it is dropped.
pub struct Shared {
    folder: PathBuf,
    token: String,
    /// The keys of this sharing: nothing outlives it.
    keys: PathBuf,
    serving: Option<tokio::runtime::Runtime>,
}

/// Shares `runtime`, which works on `folder`, with this user's other programs. What they change is
/// recorded as made by `by`. Blocking for a moment: keys are made.
pub fn share(runtime: Arc<dyn Runtime>, folder: &Path, by: &str) -> ServerResult<Shared> {
    crate::init();
    let mut random = [0u8; 16];
    getrandom::fill(&mut random).map_err(|e| ServerError::Io(std::io::Error::other(e.to_string())))?;
    let name: String = random.iter().map(|b| format!("{b:02x}")).collect();
    let keys = std::env::temp_dir().join(format!("dspk-app-{name}"));
    // Not one that is there already
    std::fs::create_dir(&keys)?;
    // From here on what was made goes when something fails
    let mut shared = Shared { folder: folder.into(), token: String::new(), keys, serving: None };
    let tls = |e: kitchen_network::NetError| ServerError::Tls(e.to_string());
    let authority = Authority::open_or_create(&shared.keys).map_err(tls)?;
    let (_, token) = authority.enroll_token(&client_name(by), Permission::Control).map_err(tls)?;
    shared.token = token.clone();
    let serving = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(1)
        .thread_name("dspk-shared")
        .enable_all()
        .build()?;
    let place = {
        let _inside = serving.enter();
        // Programs only, by WebTransport: a page has `dspk serve`
        let options = ServerOptions { http: Http::Off, ..ServerOptions::loopback("dsp-kitchen") };
        let server = Server::bind(options, Arc::new(authority), runtime)?;
        let place = Place {
            url: server.url("127.0.0.1")?,
            certificate_sha256: server.serve_info().certificate_sha256.clone(),
            token,
            pid: std::process::id(),
        };
        serving.spawn(server.run());
        place
    };
    shared.serving = Some(serving);
    place.write(folder)?;
    Ok(shared)
}

/// `by` as the registry takes a name: letters, digits, `.`, `_` and `-`.
fn client_name(by: &str) -> String {
    let kept = |c: char| if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') { c } else { '-' };
    let name: String = by.trim().chars().map(kept).take(32).collect();
    let name = name.trim_matches(['.', '-']);
    if name.is_empty() { "user".into() } else { name.into() }
}

impl Shared {
    /// The folder it works on.
    pub fn folder(&self) -> &Path {
        &self.folder
    }
}

impl Drop for Shared {
    fn drop(&mut self) {
        // Another app may have the folder open since: its file stays
        if Place::read(&self.folder).is_some_and(|p| p.token == self.token) {
            let _ = std::fs::remove_file(file_of(&self.folder));
        }
        if let Some(serving) = self.serving.take() {
            // Not waited for: a call under way ends by itself
            serving.shutdown_background();
        }
        let _ = std::fs::remove_dir_all(&self.keys);
    }
}

/// The runtime of the app that has `folder` open and shares it; `None` when no app does. Blocking,
/// for a few seconds at most. An app started again is found again: the file is read at each try.
pub fn join(folder: &Path) -> Option<Reconnecting> {
    crate::init();
    let folder = folder.canonicalize().ok()?;
    Place::read(&folder)?;
    let connect = move || {
        let place = Place::read(&folder)
            .ok_or_else(|| ServerError::Protocol("the dsp-kitchen app that had this folder open was closed".into()))?;
        let options = RemoteOptions { url: place.url, certificate_sha256: place.certificate_sha256 };
        Remote::connect_within(&options, &place.token, Some(ANSWERS))
    };
    Reconnecting::with(ReconnectOptions::default(), connect)
        .inspect_err(|e| tracing::info!("the app's runtime does not answer: {e}"))
        .ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_persons_name_becomes_a_clients() {
        assert_eq!(client_name("Ana Pérez"), "Ana-P-rez");
        assert_eq!((client_name("  "), client_name("..")), ("user".into(), "user".into()));
        assert!(client_name(&"a".repeat(200)).len() <= 32);
    }

    #[test]
    fn the_file_is_the_users_and_a_leftover_of_it_joins_nobody() {
        let folder = std::env::temp_dir().join(format!("dspk-shared-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&folder);
        std::fs::create_dir_all(&folder).unwrap();
        assert!(join(&folder).is_none(), "no app has it open");
        let place = Place {
            url: "https://127.0.0.1:9/dspk".into(),
            certificate_sha256: vec![0; 32],
            token: "t".into(),
            pid: 1,
        };
        place.write(&folder).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            assert_eq!(std::fs::metadata(file_of(&folder)).unwrap().permissions().mode() & 0o777, 0o600);
        }
        assert!(join(&folder).is_none(), "the app that wrote it is gone");
        let _ = std::fs::remove_dir_all(&folder);
    }
}
