//! The real FFT of every row of a `[rows, n]` device buffer, and its inverse, on `cubek-fft`
//! (float32; `n` a power of two). The spectrum of a row is `n / 2 + 1` complex bins, kept as
//! separate real and imaginary buffers `[rows, bins]`; the inverse is normalized (`irfft(rfft(x))
//! = x`).

use cubecl::ir::{ElemType, FloatKind};
use cubecl::prelude::*;
use cubecl::server::Handle;
use cubecl::std::tensor::TensorHandle;

const F32: ElemType = ElemType::Float(FloatKind::F32);

/// Bins of the real FFT of `n` samples.
pub const fn rfft_bins(n: usize) -> usize {
    n / 2 + 1
}

/// The spectra of `rows` rows: `re` and `im`, each `[rows, bins]` float32 on the device.
#[derive(Debug, Clone)]
pub struct Spectrum {
    pub re: Handle,
    pub im: Handle,
    pub rows: usize,
    pub bins: usize,
}

/// The real FFT of each row of `input` (`[rows, n]` float32, contiguous).
pub fn rfft_rows(client: &Client, input: Handle, rows: usize, n: usize) -> Spectrum {
    let tensor = TensorHandle::new_contiguous(vec![rows, n], input, F32);
    let (re, im) = cubek_fft::rfft(client, tensor, 1, F32);
    Spectrum { re: re.handle, im: im.handle, rows, bins: rfft_bins(n) }
}

/// The inverse of [`rfft_rows`]: `[rows, n]` float32, normalized.
pub fn irfft_rows(client: &Client, spectrum: Spectrum, n: usize) -> Handle {
    let shape = vec![spectrum.rows, spectrum.bins];
    let re = TensorHandle::new_contiguous(shape.clone(), spectrum.re, F32);
    let im = TensorHandle::new_contiguous(shape, spectrum.im, F32);
    debug_assert_eq!(spectrum.bins, rfft_bins(n));
    cubek_fft::irfft(client, re, im, 1, F32).handle
}
