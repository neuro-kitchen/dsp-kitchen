use cubecl::prelude::Client;
use dspk_ops::base::compute::{ComputeTarget, ComputeTask};
use dspk_ops::base::recording::synthetic::{SyntheticParams, SyntheticRecording};
use dspk_ops::base::{DspResult, RecordingSource, SampleFormat};
use dspk_ops::filter::{FilterBand, FilterSpec};
use dspk_ops::stages::{Stage, StageChain};
use dspk_synapse::probe::SensorLayout;

use super::*;

/// Each sorter's defaults give its chain; every switch off gives none; an edge past Nyquist is
/// an error, not dropped.
#[test]
fn filter_switches_build_the_chain() {
    let band = |low, high| Stage::Filter(FilterSpec::butterworth(BANDPASS_ORDER, FilterBand::Bandpass(low, high)));
    let open = Kilosort4Config { bandpass_high_hz: None, ..Default::default() };
    assert_eq!(
        filter_stages(&open)[1],
        Stage::Filter(FilterSpec::butterworth(BANDPASS_ORDER, FilterBand::Highpass(300.0))),
        "no upper edge: a high-pass"
    );
    assert_eq!(filter_stages(&Kilosort4Config::default()), vec![Stage::CommonAverageReference, band(300.0, 6000.0)]);
    #[cfg(feature = "emusort")]
    {
        let emusort = crate::emusort::EmusortConfig::default().kilosort4();
        assert_eq!(filter_stages(&emusort), vec![band(300.0, 5000.0)]);
        let with_notch = Kilosort4Config { do_notch: true, ..emusort };
        assert_eq!(filter_stages(&with_notch)[1], Stage::Filter(FilterSpec::notch(60.0, 30.0)));
    }
    let off = Kilosort4Config { do_car: false, do_bandpass: false, do_notch: false, ..Default::default() };
    assert!(filter_stages(&off).is_empty());
    let past_nyquist = StageChain::with_stages(filter_stages(&Kilosort4Config::default()));
    assert!(past_nyquist.validate(10_000.0).is_err(), "6 kHz is above the 5 kHz Nyquist of 10 kHz");
}

#[test]
fn duplicates_are_close_spikes_of_one_unit() {
    let spike = |sample: usize| UniversalSpike {
        sample,
        centre: 0,
        amplitude: 1.0,
        template: 0,
        size: 0,
        x_um: 0.0,
        y_um: 0.0,
        features: Vec::new(),
    };
    // Unit 0: 100, 105 (duplicate), 109 (9 after the kept 100: duplicate), 200; unit 1: 104
    let spikes: Vec<UniversalSpike> = [105, 100, 104, 200, 109].into_iter().map(spike).collect();
    let labels = [0u32, 0, 1, 0, 0];
    assert_eq!(duplicate_mask(&spikes, &labels, 10), vec![false, true, true, true, false]);
    assert_eq!(duplicate_mask(&spikes, &labels, 0), vec![true; 5]);
}

/// µV per stored step of the int16 test recording.
const I16_GAIN: f32 = 0.25;

/// A recording stored as int16 ([`I16_GAIN`] µV per step, per-channel offsets), with native
/// stored reads.
struct I16Recording {
    info: dspk_ops::base::RecordingInfo,
    data: Vec<i16>,
}

impl I16Recording {
    fn from(rec: &dyn RecordingSource) -> Self {
        let (channels, n) = (rec.info().channel_count(), rec.info().samples as usize);
        let mut values = vec![0.0f32; channels * n];
        rec.read(&(0..channels).collect::<Vec<_>>(), 0..n as u64, &mut values).unwrap();
        let offsets: Vec<f32> = (0..channels).map(|c| -300.0 + 20.0 * c as f32).collect();
        let data = values.iter().enumerate().map(|(i, v)| ((v - offsets[i / n]) / I16_GAIN).round() as i16).collect();
        let mut info = dspk_ops::base::RecordingInfo::new(
            "i16",
            channels,
            n as u64,
            rec.info().sample_rate,
            SampleFormat::I16,
            dspk_ops::base::MemoryOrder::ChannelMajor,
        )
        .with_gain(I16_GAIN, dspk_ops::base::SignalUnit::Microvolt);
        for (c, ch) in info.channels.iter_mut().enumerate() {
            ch.offset = offsets[c];
        }
        Self { info, data }
    }
}

impl RecordingSource for I16Recording {
    fn info(&self) -> &dspk_ops::base::RecordingInfo {
        &self.info
    }
    fn read(&self, channels: &[usize], samples: std::ops::Range<u64>, out: &mut [f32]) -> DspResult<()> {
        let n = dspk_ops::base::recording::check_read(&self.info, channels, &samples, out.len())?;
        let total = self.info.samples as usize;
        for (dst, &c) in out.chunks_exact_mut(n.max(1)).zip(channels) {
            let row = &self.data[c * total + samples.start as usize..c * total + samples.end as usize];
            for (o, &v) in dst.iter_mut().zip(row) {
                *o = v as f32 * I16_GAIN + self.info.channels[c].offset;
            }
        }
        Ok(())
    }
    fn read_stored(&self, channels: &[usize], samples: std::ops::Range<u64>, out: &mut [u8]) -> DspResult<()> {
        let n = dspk_ops::base::recording::check_read_stored(&self.info, channels, &samples, out.len())?;
        let total = self.info.samples as usize;
        for (dst, &c) in out.chunks_exact_mut((2 * n).max(1)).zip(channels) {
            let row = &self.data[c * total + samples.start as usize..c * total + samples.end as usize];
            for (o, &v) in dst.chunks_exact_mut(2).zip(row) {
                o.copy_from_slice(&v.to_le_bytes());
            }
        }
        Ok(())
    }
}

/// The same recording without stored reads (forces the `f32` upload).
struct F32Only<'a>(&'a I16Recording);

impl RecordingSource for F32Only<'_> {
    fn info(&self) -> &dspk_ops::base::RecordingInfo {
        self.0.info()
    }
    fn read(&self, channels: &[usize], samples: std::ops::Range<u64>, out: &mut [f32]) -> DspResult<()> {
        self.0.read(channels, samples, out)
    }
}

/// 4 channels, 1 s, and settings for windows of 1000 samples.
#[cfg(feature = "ks4")]
fn small_run() -> (SyntheticRecording, SensorLayout, Kilosort4Config) {
    let rec = SyntheticRecording::new(SyntheticParams {
        channels: 4,
        duration_sec: 1.0,
        sample_rate_hz: 30_000.0,
        ..Default::default()
    })
    .expect("synthetic recording");
    let probe = SensorLayout::from_channel_arrays(
        "4ch",
        &[0, 1, 2, 3],
        &[[0.0, 0.0], [0.0, 25.0], [0.0, 50.0], [0.0, 75.0]],
        &[0, 0, 0, 0],
    )
    .expect("probe layout");
    let config = Kilosort4Config {
        batch_size: 1000,
        nskip: 1,
        whitening_range: 4,
        th_single_ch: vec![4.0],
        ..Default::default()
    };
    (rec, probe, config)
}

#[cfg(feature = "ks4")]
struct Task<'a>(&'a dyn RecordingSource, &'a SensorLayout, &'a Kilosort4Config);

#[cfg(feature = "ks4")]
impl ComputeTask for Task<'_> {
    type Output = DspResult<Kilosort4Result>;
    fn run(self, client: Client) -> Self::Output {
        crate::Kilosort4::new(self.2.clone()).run(&client, self.0, self.1)
    }
}

/// Uploading the stored int16 values (scaled on the device) finds the same spikes as uploading
/// host-scaled `f32`.
#[cfg(feature = "ks4")]
#[test]
fn stored_upload_matches_f32_upload() {
    let (synthetic, probe, config) = small_run();
    let rec = I16Recording::from(&synthetic);
    assert!(F32Only(&rec).read_stored(&[0], 0..1, &mut [0u8; 2]).is_err(), "the wrapper has no stored reads");

    let key = |r: &Kilosort4Result| r.spikes.iter().map(|s| (s.sample, s.centre, s.template)).collect::<Vec<_>>();
    if let Ok(target) = ComputeTarget::from_env() {
        let stored = target.run(Task(&rec, &probe, &config)).expect("compute target").expect("stored run");
        let scaled = target.run(Task(&F32Only(&rec), &probe, &config)).expect("compute target").expect("f32 run");
        assert!(!stored.spikes.is_empty(), "the recording has spikes");
        assert_eq!(key(&stored), key(&scaled));
    }
}

#[cfg(feature = "ks4")]
#[test]
fn kilosort4_runs_on_synthetic_recording() {
    let (rec, probe, config) = small_run();

    if let Ok(target) = ComputeTarget::from_env() {
        let res =
            target.run(Task(&rec, &probe, &config)).expect("compute target should run").expect("runner should succeed");
        assert!(res.fitted.schedule.len() > 0);
        assert!(res.fitted.channel_delays.is_none());
        let sorting = res.to_sorting_output(Some(probe.clone()));
        assert_eq!(sorting.sorter_name, KILOSORT4_SORTER);
    }
}
