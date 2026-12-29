//! A FIR filter prepared once and run over many chunks.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use cubecl::prelude::*;
use cubecl::server::Handle;

use super::conv::{FirInputs, Shape, dispatch};
use crate::core::{DspFloat, EdgeMode};

/// Precomputed FIR artifacts reused across chunks in a streaming workspace:
/// optional complex tap spectrum for FFT overlap-save and cached shifted-tap tables per vector width.
#[derive(Clone)]
pub struct PreparedFir {
    taps: Handle,
    shape: Shape,
    edge: EdgeMode,
    spectrum: Option<(Handle, Handle)>,
    tables: Arc<Mutex<HashMap<usize, Handle>>>,
}

impl PreparedFir {
    /// Precomputes cached FIR artifacts for a causal filter of `num_taps` taps.
    pub fn causal<F: DspFloat>(client: &Client, taps: Handle, num_taps: usize, edge: EdgeMode) -> Self {
        let num_taps = num_taps.max(1);
        let spectrum = super::overlap_save::prepare_spectrum::<F>(client, &taps, num_taps, false);
        Self { taps, shape: Shape::Causal { num_taps }, edge, spectrum, tables: Arc::default() }
    }

    /// Precomputes cached FIR artifacts for a centered filter of `2 * radius + 1` taps.
    pub fn centered<F: DspFloat>(client: &Client, taps: Handle, radius: usize, edge: EdgeMode) -> Self {
        let num_taps = 2 * radius + 1;
        let spectrum = super::overlap_save::prepare_spectrum::<F>(client, &taps, num_taps, true);
        Self { taps, shape: Shape::Centered { radius }, edge, spectrum, tables: Arc::default() }
    }

    /// Executes the prepared FIR filter over `[channels, samples]` without recomputing tap spectra or
    /// rebuilding previously seen vector tap tables.
    pub fn execute<F: DspFloat>(
        &self,
        client: &Client,
        input: &Handle,
        output: &Handle,
        channels: usize,
        samples: usize,
    ) {
        let mut inputs = FirInputs::new(client, input, output, &self.taps, channels, samples, self.shape, self.edge);
        inputs.spectrum = self.spectrum.clone();
        inputs.tables = Some(self.tables.clone());
        dispatch::<F>(inputs, None);
    }
}
