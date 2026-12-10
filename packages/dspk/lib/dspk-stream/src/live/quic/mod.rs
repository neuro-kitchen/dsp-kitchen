//! The live protocol over QUIC + TLS 1.3 (ALPN `dspk-live/1`), framed as the session protocol
//! (a 4-byte big-endian length, then the protobuf encoding).
//!
//! - Device side: accept connections with [`crate::transport::Server`] (pairing, client
//!   certificates: [`crate::live::quic::server_config_live`]) and hand each to [`serve_device`].
//! - Client side: [`DeviceClient`].

mod client;
pub mod datagram;
mod server;

use std::sync::Arc;
use std::time::Duration;

pub use client::{DeviceClient, TapReceiver, ViewReceiver};
pub use server::serve_device;

/// Low-latency QUIC transport configuration shared by live servers and clients:
/// - RFC 9221 QUIC Datagrams enabled (4 MB send/receive buffers)
/// - Linux UDP GSO enabled for low-syscall packet pacing
/// - 1 ms initial RTT for lab LAN sub-millisecond startup
/// - 2048 concurrent uni-streams for MoQ per-frame/deadline streaming
pub fn live_transport_config() -> Arc<quinn::TransportConfig> {
    let mut t = quinn::TransportConfig::default();
    t.datagram_receive_buffer_size(Some(4 * 1024 * 1024));
    t.datagram_send_buffer_size(4 * 1024 * 1024);
    t.enable_segmentation_offload(true);
    t.initial_rtt(Duration::from_millis(1));
    t.max_concurrent_uni_streams(2048u32.into());
    Arc::new(t)
}

/// Whether `connection` speaks the live protocol (a device serves the session protocol too, for
/// its finished recordings: [`crate::transport::serve_session`]).
pub fn is_live(connection: &quinn::Connection) -> bool {
    connection
        .handshake_data()
        .and_then(|d| d.downcast::<quinn::crypto::rustls::HandshakeData>().ok())
        .and_then(|d| d.protocol)
        .is_some_and(|p| p == super::ALPN)
}

/// A device's server configuration: the live protocol, and the session's and pairing's, so a
/// device serves its finished recordings as `dspk serve` does.
pub fn server_config_live(
    authority: &kitchen_network::auth::Authority,
    identity: &kitchen_network::tls::ServerIdentity,
) -> crate::StreamResult<kitchen_network::tls::ServerTls> {
    crate::init();
    let service = kitchen_network::service();
    let mut tls = kitchen_network::tls::server_config_for_protocols(
        authority,
        identity,
        true,
        &[super::ALPN, service.alpn, service.pair_alpn],
    )?;
    tls.config.transport_config(live_transport_config());
    Ok(tls)
}

/// The QUIC client configuration of a device connection, trusting `trust` (the device's
/// authority, pinned at pairing) and presenting `identity`.
pub fn live_client_config(
    trust: &kitchen_network::tls::ServerTrust,
    identity: Option<&kitchen_network::auth::ClientIdentity>,
) -> crate::StreamResult<quinn::ClientConfig> {
    let mut cfg = kitchen_network::tls::client_config_for_protocol(trust, identity, super::ALPN)?;
    cfg.transport_config(live_transport_config());
    Ok(cfg)
}
