//! The device on the network: QUIC + TLS, clients pair once with a code, then connect with their
//! certificate. No certificate, no session; a lost connection never stops the device.
//!
//! One endpoint, three protocols (by the TLS application protocol each connection asks for):
//! - the live protocol (`dspk-live/1`): the device itself ([`crate::device::LiveDevice`]);
//! - the session protocol (`dspk-stream/2`): its finished recordings, listed, opened, viewed and
//!   fetched as `dspk serve` serves files (a recording still running is refused there);
//! - pairing (`dspk-pair/1`): a computer gets its certificate with a one-time code.

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use crate::live::Device;
use crate::live::quic::server_config_live;
use crate::live::quic::{is_live, serve_device};
use crate::transport::Server;
use crate::transport::files::DataRoot;
use crate::{OpenRecording, RecordingOpener, ServeOptions, StreamError, StreamResult, serve_session};
use dspk::io::live::SessionLog;
use dspk::view::{Pyramid, PyramidBuilder};
use dspk_ops::base::RecordingSource;
use kitchen_network::auth::{Authority, Permission};
use kitchen_network::discovery::Found;
use kitchen_network::tls::ServerIdentity;

use crate::device::device::LiveDevice;

/// What `serve` reports once listening.
pub struct Listening {
    pub addr: std::net::SocketAddr,
    /// A pairing code for a director (control permission), valid for a few minutes.
    pub pairing_code: Option<String>,
    /// SHA-256 of the device's authority: what a paired client pins.
    pub authority_fingerprint: String,
    /// Where pages reach the device (`/live`), if it serves them.
    pub web_addr: Option<std::net::SocketAddr>,
}

/// Opens the device's finished recordings for the session protocol: the raw data (or a derived
/// tap's store) with a min / max pyramid next to it, built in the background.
struct RecordingsOpener;

impl RecordingOpener for RecordingsOpener {
    fn open(&self, path: &Path, _source: Option<&str>) -> StreamResult<OpenRecording> {
        let folder = path.parent().unwrap_or(path);
        if folder.join(dspk::io::live::SESSION_LOG_FILE).exists() && !SessionLog::ended_cleanly(folder) {
            return Err(StreamError::Protocol(format!(
                "{}: the recording is still running: watch it through the live protocol",
                path.display()
            )));
        }
        let source: Arc<dyn RecordingSource> =
            Arc::from(dspk::io::open(path).map_err(|e| StreamError::Protocol(e.to_string()))?);
        let (pyramid, _) = Pyramid::open_or_create(source.as_ref(), Some((path, "")))
            .map_err(|e| StreamError::Protocol(e.to_string()))?;
        let pyramid = Arc::new(pyramid);
        if !pyramid.is_complete() {
            PyramidBuilder::default().run(
                source.clone(),
                pyramid.clone(),
                0,
                Arc::new(AtomicBool::new(false)),
                Arc::new(|_| {}),
            );
        }
        Ok(OpenRecording::new(source, Some(pyramid)))
    }
}

/// Serves `device` until the endpoint closes or the process is asked to stop (SIGINT, SIGTERM),
/// which ends a running recording cleanly first. `pair`: make a pairing code for a director.
/// `ready` is called once listening.
pub async fn serve(device: Arc<LiveDevice>, pair: bool, ready: impl FnOnce(&Listening)) -> anyhow::Result<()> {
    crate::init();
    let config = device.config().clone();
    let authority = Arc::new(Authority::open_or_create(&config.authority_dir())?);
    device.set_authority(authority.clone());
    let identity = ServerIdentity::SelfSigned { names: config.names.clone() };
    let tls = server_config_live(&authority, &identity)?;
    let server = Arc::new(
        Server::bind(config.listen, tls.config)?
            .with_authority(authority.clone())
            .with_pairing(config.names.clone(), false),
    );
    let addr = server.local_addr()?;
    let pairing_code = if pair { Some(authority.new_pairing_code(Permission::Control)?.display()) } else { None };
    let fingerprint = kitchen_network::auth::fingerprint(authority.ca_certificate());
    // Finished recordings, for the session protocol
    std::fs::create_dir_all(config.recordings_dir())?;
    let files = crate::Device {
        name: config.name.clone(),
        version: env!("CARGO_PKG_VERSION").into(),
        files: Some((DataRoot::new(&config.recordings_dir())?, Arc::new(RecordingsOpener) as Arc<dyn RecordingOpener>)),
        recording: None,
        jobs: None,
        runtime: String::new(),
        options: ServeOptions::default(),
        plugins: Vec::new(),
    };
    let files = Arc::new(files);
    let live: Arc<dyn Device> = device.clone();

    // Pages: the live protocol over a WebSocket (and the web app's files, if given)
    let mut web_addr = None;
    if let Some(web) = &config.web {
        use crate::transport::web::{WebServer, WebTls};
        let tls = if web.listen.ip().is_loopback() { WebTls::Plain } else { WebTls::Authority };
        let pages =
            WebServer::bind(web.listen, authority.clone(), files.clone(), config.names.clone(), web.root.clone(), tls)
                .await?
                .with_live(live.clone());
        web_addr = Some(pages.local_addr()?);
        tokio::spawn(pages.run());
    }
    // Found without an address: on the network, and by this computer's apps (a code renewed
    // before it expires)
    let kind = config
        .sources
        .first()
        .map(|s| s.kind().to_string())
        .unwrap_or_else(|| if config.videos.is_empty() { "device".into() } else { "video".into() });
    let me = kitchen_network::discovery::Found {
        name: config.name.clone(),
        kind,
        addr: addr.to_string(),
        fingerprint: fingerprint.clone(),
        code: None,
        expires_unix: None,
    };
    let _announcer = if config.discovery.announce {
        match kitchen_network::discovery::announce(&me) {
            Ok(a) => Some(a),
            Err(e) => {
                tracing::warn!("not announced on the network: {e}");
                None
            }
        }
    } else {
        None
    };
    let local_dir = config.discovery.local_dir.clone().unwrap_or_else(kitchen_network::discovery::local_dir);
    if config.discovery.local_code {
        let (authority, dir) = (authority.clone(), local_dir.clone());
        // This computer reaches it on the loopback address when it listens on every address
        let local = Found {
            addr: if addr.ip().is_unspecified() { format!("127.0.0.1:{}", addr.port()) } else { addr.to_string() },
            ..me.clone()
        };
        tokio::spawn(async move {
            let renew = std::time::Duration::from_secs(kitchen_network::pairing::CODE_MINUTES * 60 - 60);
            loop {
                match authority.new_pairing_code(Permission::Control) {
                    Ok(code) => {
                        if let Err(e) = kitchen_network::discovery::write_local(&dir, &local, &code) {
                            tracing::warn!("no pairing code for this computer ({}): {e}", dir.display());
                            return;
                        }
                    }
                    Err(e) => {
                        tracing::warn!("no pairing code for this computer: {e}");
                        return;
                    }
                }
                tokio::time::sleep(renew).await;
            }
        });
    }
    let listening = Listening { addr, pairing_code, authority_fingerprint: fingerprint, web_addr };
    ready(&listening);
    let accept = {
        let server = server.clone();
        async move {
            while let Some((connection, peer)) = server.accept().await {
                let remote = connection.remote_address();
                if is_live(&connection) {
                    let device = live.clone();
                    tokio::spawn(async move {
                        if let Err(e) = serve_device(connection, peer.clone(), device).await {
                            tracing::info!("{} ({remote}) left: {e}", peer.name);
                        }
                    });
                } else {
                    let files = files.clone();
                    tokio::spawn(async move {
                        if let Err(e) = serve_session(connection, peer.clone(), files).await {
                            tracing::info!("{} ({remote}, recordings) left: {e}", peer.name);
                        }
                    });
                }
            }
        }
    };
    tokio::select! {
        _ = accept => {}
        why = shutdown_signal() => {
            tracing::info!("{why}: stopping");
            let d = device.clone();
            tokio::task::spawn_blocking(move || d.shutdown(why)).await?;
            kitchen_network::discovery::remove_local(&local_dir, &config.name);
            server.close();
        }
    }
    Ok(())
}

/// The first of SIGINT (Ctrl+C) and SIGTERM (`podman stop`, systemd).
async fn shutdown_signal() -> &'static str {
    #[cfg(unix)]
    {
        let Ok(mut term) = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) else {
            let _ = tokio::signal::ctrl_c().await;
            return "interrupted";
        };
        tokio::select! {
            _ = tokio::signal::ctrl_c() => "interrupted",
            _ = term.recv() => "terminated",
        }
    }
    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
        "interrupted"
    }
}
