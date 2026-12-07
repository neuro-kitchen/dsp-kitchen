//! Errors of a stream session.

use std::fmt;

/// What went wrong in a stream session.
#[derive(Debug, thiserror::Error)]
pub enum StreamError {
    #[error("I/O: {0}")]
    Io(#[from] std::io::Error),
    #[error("TLS: {0}")]
    Tls(String),
    #[cfg(not(target_family = "wasm"))]
    #[error("connect: {0}")]
    Connect(#[from] quinn::ConnectError),
    #[cfg(not(target_family = "wasm"))]
    #[error("connection: {0}")]
    Connection(#[from] quinn::ConnectionError),
    #[cfg(not(target_family = "wasm"))]
    #[error("read: {0}")]
    Read(#[from] quinn::ReadExactError),
    #[cfg(not(target_family = "wasm"))]
    #[error("write: {0}")]
    Write(#[from] quinn::WriteError),
    #[error("message of {len} bytes exceeds the {max}-byte limit")]
    TooLarge { len: usize, max: usize },
    #[error("stream ended inside a message")]
    Truncated,
    #[error("decode: {0}")]
    Decode(#[from] prost::DecodeError),
    /// The peer sent something the protocol does not allow.
    #[error("protocol: {0}")]
    Protocol(String),
    /// The server refused or failed a request, and said why.
    #[error("server: {0}")]
    Server(String),
    #[error(transparent)]
    Dsp(#[from] dspk_ops::base::DspError),
}

impl StreamError {
    pub(crate) fn protocol(message: impl fmt::Display) -> Self {
        Self::Protocol(message.to_string())
    }

    /// What to tell a client about this error (the reason, without the kind's prefix).
    pub fn reason(&self) -> String {
        match self {
            Self::Protocol(m) | Self::Server(m) | Self::Tls(m) => m.clone(),
            other => other.to_string(),
        }
    }

    /// The peer closed the connection (a client leaving), not a failure.
    #[cfg(not(target_family = "wasm"))]
    pub fn is_closed_by_peer(&self) -> bool {
        use quinn::{ConnectionError, ReadError, ReadExactError};
        matches!(
            self,
            Self::Connection(ConnectionError::ApplicationClosed(_) | ConnectionError::LocallyClosed)
                | Self::Read(ReadExactError::ReadError(ReadError::ConnectionLost(
                    ConnectionError::ApplicationClosed(_) | ConnectionError::LocallyClosed
                )))
        )
    }
}

pub type StreamResult<T> = Result<T, StreamError>;

/// kitchen-network's errors (authority, TLS, pairing), kind for kind.
impl From<kitchen_network::NetError> for StreamError {
    fn from(e: kitchen_network::NetError) -> Self {
        use kitchen_network::NetError as N;
        match e {
            N::Io(e) => Self::Io(e),
            N::Tls(m) => Self::Tls(m),
            #[cfg(not(target_family = "wasm"))]
            N::Connect(e) => Self::Connect(e),
            #[cfg(not(target_family = "wasm"))]
            N::Connection(e) => Self::Connection(e),
            #[cfg(not(target_family = "wasm"))]
            N::Read(e) => Self::Read(e),
            #[cfg(not(target_family = "wasm"))]
            N::Write(e) => Self::Write(e),
            N::TooLarge { len, max } => Self::TooLarge { len, max },
            N::Protocol(m) => Self::Protocol(m),
            N::Server(m) => Self::Server(m),
        }
    }
}
