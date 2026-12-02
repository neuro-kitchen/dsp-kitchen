//! Recordings read by neuro-io as dspk sources (plan 52: neuro-io reads every vendor format;
//! dspk's source model, rates and units stay dspk's).
//!
//! [`NeuroRecording`] wraps any [`neuro_io::recording::Recording`]: its info becomes a dspk
//! [`RecordingInfo`] (rates and start times as exact rationals; electrical values in µV, as dspk
//! reports them, from the volts neuro-io gives), reads go through it, and stored reads
//! (`read_stored`, for scaling on the device) pass through when the file offers them.

use std::ops::Range;
use std::sync::Arc;

use dspk_ops::base::{
    ChannelInfo, DspError, DspResult, MemoryOrder, RationalTime, RecordingInfo, RecordingSource, SampleFormat,
    SampleRate, SignalUnit,
};
use neuro_io::recording::Recording;

/// A neuro-io recording as a dspk [`RecordingSource`].
pub struct NeuroRecording {
    inner: Arc<dyn Recording>,
    info: RecordingInfo,
    /// Per channel, what turns the values neuro-io reads into this info's units:
    /// `value * scale + offset`.
    scale: Vec<(f32, f32)>,
}

impl NeuroRecording {
    /// Adapts `inner`: volts become µV, millivolts µV, other units stay as they are.
    pub fn new(inner: Arc<dyn Recording>) -> DspResult<Self> {
        let src = inner.info();
        let (unit, factor) = unit_of(&src.unit);
        let channels = src
            .channels
            .iter()
            .map(|c| ChannelInfo {
                name: c.name.clone(),
                gain: (c.gain * factor) as f32,
                offset: (c.offset * factor) as f32,
                unit: unit.clone(),
            })
            .collect();
        let mut metadata = src.metadata.clone();
        if !src.description.is_empty() {
            metadata.entry("description".into()).or_insert_with(|| src.description.clone());
        }
        if !src.storage.is_empty() {
            metadata.entry("storage".into()).or_insert_with(|| src.storage.clone());
        }
        let info = RecordingInfo {
            name: src.name.clone(),
            channels,
            samples: src.samples,
            sample_rate: SampleRate::new(src.sample_rate)?,
            format: sample_format(src.stored_as)?,
            order: order_of(src.order),
            start_time: RationalTime::from_seconds_f64(src.start_time.max(0.0))?,
            metadata,
        };
        let scale = vec![(factor as f32, 0.0); info.channels.len()];
        Ok(Self { inner, info, scale })
    }

    /// Boxed, for a [`crate::io::Format`]'s `open`.
    pub fn boxed(inner: impl Recording + 'static) -> DspResult<Box<dyn RecordingSource>> {
        Ok(Box::new(Self::new(Arc::new(inner))?))
    }

    /// Replaces the info (names, gains, units, metadata), keeping the samples: for a file whose
    /// scale lives elsewhere (a SpikeGLX `.cbin`'s `.meta`). The recording must read its stored
    /// values unscaled (unit gain, no offset), as an mtscomp file does; `info`'s gains then apply.
    pub fn with_info(mut self, info: RecordingInfo) -> DspResult<Self> {
        let src = self.inner.info();
        if src.channels.iter().any(|c| c.gain != 1.0 || c.offset != 0.0) {
            return Err(DspError::InvalidConfig(format!("{}: its values are already scaled", src.name)));
        }
        if info.channels.len() != src.channels.len() {
            return Err(DspError::InvalidConfig(format!(
                "{} has {} channels, the info {}",
                src.name,
                src.channels.len(),
                info.channels.len()
            )));
        }
        self.scale = info.channels.iter().map(|c| (c.gain, c.offset)).collect();
        self.info = RecordingInfo { samples: self.info.samples, ..info };
        Ok(self)
    }

    /// The neuro-io recording read.
    pub fn inner(&self) -> &Arc<dyn Recording> {
        &self.inner
    }
}

impl RecordingSource for NeuroRecording {
    fn info(&self) -> &RecordingInfo {
        &self.info
    }

    fn read(&self, channels: &[usize], samples: Range<u64>, out: &mut [f32]) -> DspResult<()> {
        // This info's units in the same pass where the format decodes its samples
        if channels.iter().all(|&c| self.scale[c] == (1.0, 0.0)) {
            return Ok(self.inner.read(channels, samples, out)?);
        }
        let rescale: Vec<(f64, f64)> =
            channels.iter().map(|&c| (f64::from(self.scale[c].0), f64::from(self.scale[c].1))).collect();
        Ok(self.inner.read_rescaled(channels, samples, out, &rescale)?)
    }

    fn read_stored(&self, channels: &[usize], samples: Range<u64>, out: &mut [u8]) -> DspResult<()> {
        if self.inner.read_stored(channels, samples, out)? {
            Ok(())
        } else {
            Err(DspError::UnsupportedFormat(format!("{}: stored {} reads", self.info.name, self.info.format.name())))
        }
    }

    fn chunk_samples(&self) -> Option<u64> {
        self.inner.chunk_samples()
    }
}

/// dspk's unit for a neuro-io unit string, and the factor from one to the other.
fn unit_of(unit: &str) -> (SignalUnit, f64) {
    match unit.trim() {
        "V" | "volt" | "volts" | "Volt" | "Volts" => (SignalUnit::Microvolt, 1e6),
        "mV" | "millivolt" | "millivolts" => (SignalUnit::Microvolt, 1e3),
        "uV" | "µV" | "μV" | "microvolt" | "microvolts" => (SignalUnit::Microvolt, 1.0),
        "A" | "ampere" | "amperes" => (SignalUnit::Microampere, 1e6),
        "" | "a.u." | "1" | "dimensionless" => (SignalUnit::Dimensionless, 1.0),
        other => (SignalUnit::Other(other.to_string()), 1.0),
    }
}

/// dspk's sample format for a neuro-io sample type.
pub fn sample_format(t: neuro_io::sample::SampleType) -> DspResult<SampleFormat> {
    use neuro_io::sample::SampleType as T;
    Ok(match t {
        T::I8 => SampleFormat::I8,
        T::I16 => SampleFormat::I16,
        T::U16 => SampleFormat::U16,
        T::I32 => SampleFormat::I32,
        T::F32 => SampleFormat::F32,
        T::F64 => SampleFormat::F64,
        other => return Err(DspError::UnsupportedFormat(format!("stored as {other:?}"))),
    })
}

fn order_of(o: neuro_io::sample::MemoryOrder) -> MemoryOrder {
    match o {
        neuro_io::sample::MemoryOrder::ChannelMajor => MemoryOrder::ChannelMajor,
        // Packets (blocks of samples per channel) are read through `read`: time-major is what
        // dspk assumes of interleaved files, and no native read is offered
        _ => MemoryOrder::TimeMajor,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use neuro_io::MemoryRecording;

    #[test]
    fn volts_become_microvolts_and_reads_follow() {
        // Two channels, 3 samples, in volts (channel-major)
        let rec = MemoryRecording::new("t", vec![1e-6, 2e-6, 3e-6, 0.0, -1e-6, 4e-6], 2, 1000.0, "V").unwrap();
        let src = NeuroRecording::new(Arc::new(rec)).unwrap();
        assert_eq!(src.info().channels[0].unit, SignalUnit::Microvolt);
        assert_eq!(src.info().sample_rate.rate_hz(), 1000.0);
        let mut out = vec![0.0; 6];
        src.read(&[0, 1], 0..3, &mut out).unwrap();
        let want = [1.0, 2.0, 3.0, 0.0, -1.0, 4.0];
        assert!(out.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-4), "{out:?}");
    }
}
