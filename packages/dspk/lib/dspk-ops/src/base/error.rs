use thiserror::Error;

pub type DspResult<T> = Result<T, DspError>;

#[derive(Error, Debug, Clone, PartialEq)]
pub enum DspError {
    #[error("Invalid channel index: requested {channel}, total channels {total}")]
    InvalidChannel { channel: usize, total: usize },

    #[error("Shape mismatch: expected {expected:?}, got {actual:?}")]
    ShapeMismatch { expected: Vec<usize>, actual: Vec<usize> },

    #[error("Invalid sample rate: {rate_hz} Hz (must be positive and non-zero)")]
    InvalidSampleRate { rate_hz: f64 },

    #[error("Buffer overrun: capacity {capacity}, attempted {requested}")]
    BufferOverrun { capacity: usize, requested: usize },

    #[error("Buffer underrun: available {available}, attempted {requested}")]
    BufferUnderrun { available: usize, requested: usize },

    #[error("Device compute error: {0}")]
    ComputeError(String),

    #[error("Invalid configuration: {0}")]
    InvalidConfig(String),

    #[error("Sample range {start}..{end} is outside 0..{total}")]
    SampleRange { start: u64, end: u64, total: u64 },

    #[error("I/O error: {0}")]
    Io(String),

    #[error("Unsupported format: {0}")]
    UnsupportedFormat(String),
}

/// neuro-io reads the files (plan 52): its errors are I/O, unsupported formats, or bad contents.
impl From<neuro_io::Error> for DspError {
    fn from(e: neuro_io::Error) -> Self {
        match e {
            neuro_io::Error::Io { .. } => DspError::Io(e.to_string()),
            neuro_io::Error::Unsupported(_) | neuro_io::Error::UnknownFormat(_) => {
                DspError::UnsupportedFormat(e.to_string())
            }
            neuro_io::Error::Channel { channel, total } => DspError::InvalidChannel { channel, total },
            _ => DspError::InvalidConfig(e.to_string()),
        }
    }
}

impl From<kitchen_math::MathError> for DspError {
    fn from(e: kitchen_math::MathError) -> Self {
        match e {
            kitchen_math::MathError::InvalidConfig(text) => DspError::InvalidConfig(text),
            other => DspError::InvalidConfig(other.to_string()),
        }
    }
}

impl From<std::io::Error> for DspError {
    fn from(e: std::io::Error) -> Self {
        DspError::Io(e.to_string())
    }
}
