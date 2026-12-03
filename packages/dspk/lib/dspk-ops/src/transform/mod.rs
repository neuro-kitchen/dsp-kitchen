//! Transforms of a signal into another domain, and back: not filters (a filter maps a signal to a
//! signal of the same kind), but the representations filters, features and detectors work in.
//!
//! - [`fft`]: the real FFT of every row of a device buffer and its inverse (`cubek-fft`); the
//!   long FIR filters (overlap-save) and spectra use it.
//! - [`wavelet`]: the discrete wavelet transform (Haar), on the host and on the device.

pub mod fft;
pub mod wavelet;

pub use fft::{Spectrum, irfft_rows, rfft_bins, rfft_rows};
pub use wavelet::{execute_haar_dwt, haar_dwt};
