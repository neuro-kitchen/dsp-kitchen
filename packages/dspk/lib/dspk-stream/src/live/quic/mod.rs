//! The live protocol over QUIC + TLS 1.3 (ALPN `dspk-live/1`), framed as the session protocol
//! (a 4-byte big-endian length, then the protobuf encoding).
//!
//! - Device side: accept connections with [`crate::transport::Server`] (pairing, client
//!   certificates: [`crate::live::quic::server_config_live`]) and hand each to [`serve_device`].
//! - Client side: [`DeviceClient`].

mod client;
mod frames;
mod server;

use std::sync::Arc;

pub use client::{DeviceClient, TapReceiver, ViewReceiver};
pub use server::serve_device;

/// The QUIC settings of live servers and clients: kitchen-stream's for a lab network (datagrams
/// on, segmentation offload, 1 ms first round-trip estimate, 2048 one-way streams in flight).
pub fn live_transport_config() -> Arc<quinn::TransportConfig> {
    kitchen_stream::quic::transport_config()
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
