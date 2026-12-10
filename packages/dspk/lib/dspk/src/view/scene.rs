//! dsp-kitchen's signals for kitchen's scene store: any [`SignalBackend`] (every format dspk's
//! readers open, a computed signal, a remote session) as a [`DenseSource`], so a scene's series
//! can be read through dsp-kitchen (`Store::give_source`). Reads stay scaled `f32` in each
//! channel's unit; the shape names the stored dtype.

use std::ops::Range;
use std::sync::Arc;

use dspk_ops::base::{RecordingInfo, SampleFormat};
use kitchen_scene_store::{DenseShape, DenseSource, StoreError, StoreResult};

use super::signal::SignalBackend;

/// A dsp-kitchen signal as a dense source.
pub struct SceneSource {
    signal: Arc<dyn SignalBackend>,
    shape: DenseShape,
}

impl SceneSource {
    pub fn new(signal: Arc<dyn SignalBackend>) -> Self {
        let shape = shape_of(signal.info());
        Self { signal, shape }
    }
}

/// The scene's description of a recording: the dtype as the standard names it, the unit when
/// every channel has the same.
pub fn shape_of(info: &RecordingInfo) -> DenseShape {
    let dtype = match info.format {
        SampleFormat::I8 => "int8",
        SampleFormat::U8 => "uint8",
        SampleFormat::I16 => "int16",
        SampleFormat::U16 => "uint16",
        SampleFormat::I24 => "int24",
        SampleFormat::I32 => "int32",
        SampleFormat::F16 => "float16",
        SampleFormat::F32 => "float32",
        SampleFormat::F64 => "float64",
    };
    let first = info.channels.first().map(|c| c.unit.symbol().to_string());
    let unit = first.filter(|u| info.channels.iter().all(|c| c.unit.symbol() == u));
    DenseShape {
        channels: info.channel_count(),
        samples: info.samples,
        rate: info.sample_rate_hz(),
        dtype: dtype.into(),
        unit,
    }
}

impl DenseSource for SceneSource {
    fn shape(&self) -> &DenseShape {
        &self.shape
    }

    fn read(&self, channels: &[usize], samples: Range<u64>, out: &mut [f32]) -> StoreResult<()> {
        kitchen_scene_store::source::check_read(&self.shape, channels, &samples, out.len())?;
        self.signal.read(channels, samples, out).map_err(|e| StoreError::Io(e.to_string()))
    }
}
