//! Host-side (f64) IIR filter design.
//!
//! Filters are described by a [`FilterSpec`] (what to build and how to run it) and designed into a
//! cascade of second-order sections ([`Sos`]) that the SOS kernel executes. Designs are equivalent
//! to `scipy.signal.butter(..., output="sos")` and `scipy.signal.iirnotch`.
//!
//! **Precision rule for recursive filters.** Designed in f64 here; run in float32 or wider by the
//! kernel's state-variable sections, never float16 or bfloat16: rounding a design's coefficients
//! moves poles next to z = 1, and at half precision they leave the unit circle (a 4–8 Hz order-4
//! Butterworth gave NaN: braindecode #1657). float32 holds: the device stays at float32's rounding
//! floor down to cutoff ratios of 1.7e-5 (tests: `filter_scipy::device_low_cutoffs_match_f64_reference`,
//! and `accuracy`, the sweep over orders 1–16 and cutoff ratios 1e-4–0.45, which also checks every
//! section stays stable rounded to float32).
//!
//! **Settling.** A window processed with [`FilterSpec::settling_with`]`(rate, tol)` of context
//! differs from the whole recording by at most `tol` of the input's peak; previews use
//! [`DEFAULT_SETTLING_TOLERANCE`], batch runs one count of the stored data
//! ([`settling_tolerance_for`]).

mod butterworth;
mod notch;
mod sos;

pub use butterworth::{bessel_sos, butterworth_sos, chebyshev1_sos};
pub use notch::notch_sos;
pub use sos::{DEFAULT_SETTLING_TOLERANCE, Section, Sos};

pub use crate::error::OpsError;

/// Frequency band of a Butterworth filter, cutoffs in Hz.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FilterBand {
    Lowpass(f64),
    Highpass(f64),
    Bandpass(f64, f64),
    Bandstop(f64, f64),
}

/// How a filter is applied along time.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FilterMode {
    /// Causal, one pass (`sosfilt`). Usable on live streams with carried state.
    Forward,
    /// Zero phase: forward then backward pass (`sosfiltfilt`); squares the magnitude response.
    /// Needs future samples, so chunked use requires a right halo.
    #[default]
    ForwardBackward,
}

/// Where a [`FilterMode::Forward`] pass starts. Forward-backward passes always start from the steady
/// state of their first sample, as `sosfiltfilt` does.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FilterStart {
    /// As if the input had been zero before the first sample (`sosfilt` without `zi`): a DC level
    /// produces a step transient.
    #[default]
    Rest,
    /// From the steady state of the first sample (`sosfilt` with `zi = sosfilt_zi · x[0]`): no step
    /// transient, so halo windows over DC-heavy data settle with less context.
    SteadyState,
}

/// Filter design.
#[derive(Debug, Clone, PartialEq)]
pub enum FilterDesign {
    /// Butterworth of any order (per edge for band filters, as in scipy).
    Butterworth { order: usize, band: FilterBand },
    /// Chebyshev type I of any order with `ripple_db` of pass-band ripple (`cheby1`).
    Chebyshev1 { order: usize, ripple_db: f64, band: FilterBand },
    /// Bessel of any order (per edge for band filters), phase-normalised (`scipy.signal.bessel`).
    Bessel { order: usize, band: FilterBand },
    /// Second-order notch at `freq_hz` with quality factor `q` (`iirnotch`).
    Notch { freq_hz: f64, q: f64 },
    /// Explicit second-order sections, already designed for the target sample rate.
    Sos(Sos),
}

/// A filter to design, the direction(s) it runs in, and where forward passes start.
#[derive(Debug, Clone, PartialEq)]
pub struct FilterSpec {
    pub design: FilterDesign,
    pub mode: FilterMode,
    pub start: FilterStart,
}

/// Default Butterworth order, matching SpikeInterface's `bandpass_filter` / `highpass_filter`.
pub const DEFAULT_BUTTERWORTH_ORDER: usize = 5;

impl FilterSpec {
    pub fn butterworth(order: usize, band: FilterBand) -> Self {
        Self {
            design: FilterDesign::Butterworth { order, band },
            mode: FilterMode::default(),
            start: FilterStart::default(),
        }
    }

    pub fn bandpass(low_hz: f64, high_hz: f64) -> Self {
        Self::butterworth(DEFAULT_BUTTERWORTH_ORDER, FilterBand::Bandpass(low_hz, high_hz))
    }

    pub fn highpass(cutoff_hz: f64) -> Self {
        Self::butterworth(DEFAULT_BUTTERWORTH_ORDER, FilterBand::Highpass(cutoff_hz))
    }

    pub fn lowpass(cutoff_hz: f64) -> Self {
        Self::butterworth(DEFAULT_BUTTERWORTH_ORDER, FilterBand::Lowpass(cutoff_hz))
    }

    pub fn bandstop(low_hz: f64, high_hz: f64) -> Self {
        Self::butterworth(DEFAULT_BUTTERWORTH_ORDER, FilterBand::Bandstop(low_hz, high_hz))
    }

    pub fn chebyshev1(order: usize, ripple_db: f64, band: FilterBand) -> Self {
        Self {
            design: FilterDesign::Chebyshev1 { order, ripple_db, band },
            mode: FilterMode::default(),
            start: FilterStart::default(),
        }
    }

    /// Bessel of `order` per edge (phase-normalised, as `scipy.signal.bessel`), zero phase.
    pub fn bessel(order: usize, band: FilterBand) -> Self {
        Self {
            design: FilterDesign::Bessel { order, band },
            mode: FilterMode::default(),
            start: FilterStart::default(),
        }
    }

    pub fn notch(freq_hz: f64, q: f64) -> Self {
        Self { design: FilterDesign::Notch { freq_hz, q }, mode: FilterMode::default(), start: FilterStart::default() }
    }

    pub fn sos(sos: Sos) -> Self {
        Self { design: FilterDesign::Sos(sos), mode: FilterMode::default(), start: FilterStart::default() }
    }

    /// Returns the same filter with `order` (Butterworth / Chebyshev; ignored for notch / explicit SOS).
    pub fn with_order(mut self, new_order: usize) -> Self {
        if let FilterDesign::Butterworth { order, .. }
        | FilterDesign::Chebyshev1 { order, .. }
        | FilterDesign::Bessel { order, .. } = &mut self.design
        {
            *order = new_order;
        }
        self
    }

    pub fn with_mode(mut self, mode: FilterMode) -> Self {
        self.mode = mode;
        self
    }

    /// Returns the same filter starting forward passes at `start`.
    pub fn with_start(mut self, start: FilterStart) -> Self {
        self.start = start;
        self
    }

    /// Designs the second-order sections for `sample_rate` Hz, validating the parameters.
    ///
    /// # Errors
    ///
    /// [`OpsError`] when the design is invalid at `sample_rate`: non-positive sample rate, zero
    /// order, a cutoff outside `(0, Nyquist)`, band edges out of order, a bad `q` or ripple.
    /// Explicit sections fail [`Sos::validate`].
    pub fn design(&self, sample_rate: f64) -> Result<Sos, OpsError> {
        match &self.design {
            FilterDesign::Butterworth { order, band } => butterworth_sos(*order, *band, sample_rate),
            FilterDesign::Chebyshev1 { order, ripple_db, band } => {
                chebyshev1_sos(*order, *ripple_db, *band, sample_rate)
            }
            FilterDesign::Bessel { order, band } => bessel_sos(*order, *band, sample_rate),
            FilterDesign::Notch { freq_hz, q } => notch_sos(*freq_hz, *q, sample_rate),
            FilterDesign::Sos(sos) => {
                sos.validate()?;
                Ok(sos.clone())
            }
        }
    }

    /// `(left, right)` samples needed around a chunk for its interior to match whole-recording
    /// filtering (impulse response decayed below [`DEFAULT_SETTLING_TOLERANCE`]).
    ///
    /// # Errors
    ///
    /// As [`Self::design`].
    pub fn settling(&self, sample_rate: f64) -> Result<(usize, usize), OpsError> {
        self.settling_with(sample_rate, DEFAULT_SETTLING_TOLERANCE)
    }

    /// [`Self::settling`] with the impulse response decayed below `tol` of its total: a window
    /// processed with this context differs from the whole recording by at most `tol` of the
    /// input's peak (|y − y_whole| ≤ Σ_{k>L} |h[k]| · max|x| ≤ tol · max|x| · Σ|h|, the tail
    /// bound the settling length is chosen by). [`settling_tolerance_for`] picks `tol` from the
    /// data.
    ///
    /// # Errors
    ///
    /// As [`Self::design`].
    pub fn settling_with(&self, sample_rate: f64, tol: f64) -> Result<(usize, usize), OpsError> {
        let s = self.design(sample_rate)?.settling_samples(tol);
        Ok(match self.mode {
            FilterMode::Forward => (s, 0),
            FilterMode::ForwardBackward => (s, s),
        })
    }
}

/// The settling tolerance at which a window's edge error is below one count of `format`, the
/// stored values' resolution (relative to full scale): 2⁻¹⁵ for 16-bit integers, 2⁻²³ (float32's
/// own resolution, the floor of computing in float32) for 24- and 32-bit integers and floats. Never
/// looser than [`DEFAULT_SETTLING_TOLERANCE`] (8-bit data keeps it). What a batch run or a sort
/// uses; a preview keeps the default (its edges are tested at 1e-3 of the scale).
pub fn settling_tolerance_for(format: crate::base::SampleFormat) -> f64 {
    use crate::base::SampleFormat as F;
    let count = match format {
        F::I8 | F::U8 => 2f64.powi(-7),
        F::I16 | F::U16 => 2f64.powi(-15),
        F::F16 => 2f64.powi(-10),
        F::I24 | F::I32 | F::F32 | F::F64 => 2f64.powi(-23),
    };
    count.min(DEFAULT_SETTLING_TOLERANCE)
}

pub(crate) fn check_sample_rate(fs: f64) -> Result<(), OpsError> {
    if fs.is_finite() && fs > 0.0 { Ok(()) } else { Err(OpsError::InvalidSampleRate(fs)) }
}

pub(crate) fn check_cutoff(cutoff_hz: f64, fs: f64) -> Result<(), OpsError> {
    let nyquist_hz = fs / 2.0;
    if cutoff_hz.is_finite() && cutoff_hz > 0.0 && cutoff_hz < nyquist_hz {
        Ok(())
    } else {
        Err(OpsError::CutoffOutOfRange { cutoff_hz, nyquist_hz })
    }
}
