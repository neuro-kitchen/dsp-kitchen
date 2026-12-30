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

/// A core's recordings, wherever the core is, as a viewer's signals.
pub mod core_signal;
/// A device next to a sensor: live sources, a causal chain, taps, recording, one director and many
/// viewers (the program is apps/live's `dspk-device`).
#[cfg(all(feature = "live", not(target_family = "wasm")))]
pub mod device;
pub mod engine;
pub mod error;
/// Devices (live sources, taps, a director): not in a browser page yet.
#[cfg(all(feature = "live", not(target_family = "wasm")))]
pub mod live;
pub mod plugin;
pub mod protocol;
pub mod remote;
/// An open app's runtime for the programs of the same computer that work on the same folder.
#[cfg(not(target_family = "wasm"))]
pub mod shared;
#[cfg(not(target_family = "wasm"))]
pub mod transport;
/// A browser page's connection to its server (a WebSocket), as a [`Link`].
#[cfg(target_family = "wasm")]
pub mod web_client;
/// A page's connection to its engine worker (`dspk-engine-web`), as a [`Link`].
#[cfg(target_family = "wasm")]
pub mod worker_client;

/// dspk's names on the wire (kitchen-network uses them everywhere): the protocols, the pairing
/// identities, `/dspk`, and the authority's name. Changing one would break every pairing made.
pub const SERVICE: kitchen_network::Service =
    kitchen_network::Service { name: "dspk", alpn: protocol::ALPN, pair_alpn: protocol::PAIR_ALPN };

/// Puts dspk's names in place (kitchen-network's [`kitchen_network::set_service`]). Every program
/// calls it first; the servers, clients and pairing here call it too.
pub fn init() {
    let ours = kitchen_network::set_service(SERVICE);
    debug_assert!(ours, "another project's service was set before dspk's");
}

pub use core_signal::{CoreSignal, CoreSource, ViewsBy};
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
    DEFAULT_MAX_CONNECTIONS, DEFAULT_MAX_REQUEST_BYTES, Device, MAX_VIEW_COLUMNS, MAX_VIEW_VALUES, OpenRecording,
    Pacing, REFUSED_CLIENT, RecordingOpener, ServeOptions, Server, Session, SignalReceiver, ViewProcessor,
    checked_view, serve_recording, serve_session,
};
