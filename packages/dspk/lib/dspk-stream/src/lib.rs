//! Network sessions for continuous multi-channel signals: a server streams a recording, a client
//! receives its exact description, its stored samples, and envelopes of any view.
//!
//! - [`protocol`]: the messages (generated from `proto/dspk_stream.proto`), their framing, and
//!   conversions to and from dspk-core / dspk-view types.
//! - [`transport`]: QUIC + TLS 1.3 endpoints, the server session and the client session.
//! - [`live`]: devices (live sources, taps, a director): draft, messages only.
//!
//! Local recording I/O lives in `dspk-io`; envelopes and pyramids in `dspk-view` (a server answers
//! views with them).

/// A device next to a sensor: live sources, a causal chain, taps, recording, one director and many
/// viewers (the program is apps/live's `dspk-device`).
#[cfg(all(feature = "live", not(target_family = "wasm")))]
pub mod device;
pub mod engine;
pub mod error;
/// Devices (live sources, taps, a director): not in a browser page yet.
#[cfg(all(feature = "live", not(target_family = "wasm")))]
pub mod live;
pub mod pair;
pub mod plugin;
pub mod protocol;
pub mod remote;
#[cfg(not(target_family = "wasm"))]
pub mod transport;
/// A browser page's connection to its server (a WebSocket), as a [`Link`].
#[cfg(target_family = "wasm")]
pub mod web_client;
/// A page's connection to its engine worker (`dspk-engine-web`), as a [`Link`].
#[cfg(target_family = "wasm")]
pub mod worker_client;

pub use error::{StreamError, StreamResult};
pub use plugin::{PluginContext, ServerPlugin};
pub use remote::{Link, RemoteSignal, RemoteSource, Target, plugin_call, sources_over};
/// Files under a server's data root (safe paths, listings).
#[cfg(not(target_family = "wasm"))]
pub use transport::files;
/// Jobs a server runs for its clients (sorts), one at a time.
#[cfg(not(target_family = "wasm"))]
pub use transport::jobs;
#[cfg(not(target_family = "wasm"))]
pub use transport::{
    Authority, ClientIdentity, ClientRecord, DEFAULT_MAX_CONNECTIONS, DEFAULT_MAX_REQUEST_BYTES, Device, Enrollment,
    MAX_VIEW_COLUMNS, MAX_VIEW_VALUES, OpenRecording, Pacing, Peer, Permission, REFUSED_CLIENT, RecordingOpener,
    ServeOptions, Server, ServerIdentity, ServerTls, ServerTrust, Session, SignalReceiver, ViewProcessor, checked_view,
    client_config, client_config_with, serve_recording, serve_session, server_config, server_config_with_clients,
};
