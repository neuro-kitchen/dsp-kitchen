//! The out-of-core sorter returns the same spikes for any batch size, and the same as one pass over
//! the whole recording (filter → detect → deduplicate).

use dspk_ops::base::{MemoryRecording, RecordingSource};
use dspk_ops::pipeline::{Pipeline, PipelineStage, PipelineWorkspace};
use dspk_synapse::detection::{DeduplicatedSpike, deduplicate_spikes_spatial, detect_spikes_threshold_with_sigma};
use dspk_synapse::io::probe::{Position3D, SensorLayout, SensorSite};
use dspk_synapse::streaming::{StreamingDetectionConfig, StreamingDetector, calibrate_noise};

const FS: f64 = 30_000.0;
const CHANNELS: usize = 16;
const SECONDS: usize = 12;

fn probe() -> SensorLayout {
    // Two-column staggered layout, 20 µm pitch.
    let sites = (0..CHANNELS)
        .map(|c| SensorSite::new(c, Position3D::new((c % 2) as f32 * 32.0, (c / 2) as f32 * 20.0, 0.0), 0))
        .collect();
    SensorLayout::new("synthetic-16", sites)
}

/// Deterministic Gaussian noise (xorshift + Box-Muller).
fn noise(n: usize, seed: u64, sigma: f32) -> Vec<f32> {
    let mut state = seed | 1;
    let mut uniform = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        ((state >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    };
    (0..n)
        .map(|_| {
            let (u1, u2) = (uniform(), uniform());
            ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32 * sigma
        })
        .collect()
}

/// Spike times: on and around every boundary of the tested batch sizes, plus a regular train.
fn spike_times() -> Vec<(usize, usize)> {
    let n = SECONDS * FS as usize;
    let mut times = Vec::new();
    for batch in [30_000usize, 111_000, 300_000] {
        for edge in (batch..n).step_by(batch) {
            for dt in [-40isize, -3, 0, 2, 37] {
                times.push((edge as isize + dt) as usize);
            }
        }
    }
    times.extend((5_000..n - 5_000).step_by(7_919));
    times.retain(|t| burst_edges().iter().all(|e| t.abs_diff(*e) > 300));
    times.sort_unstable();
    times.dedup_by(|a, b| *a - *b < 90); // keep spikes further apart than 3 ms
    times.into_iter().enumerate().map(|(i, t)| (t, (i * 5) % CHANNELS)).collect()
}

fn burst_edges() -> [usize; 2] {
    [60_000, 150_000]
}

fn recording() -> MemoryRecording {
    let n = SECONDS * FS as usize;
    let mut data = noise(CHANNELS * n, 0x5eed, 4.0);
    // Offsets like real probes.
    for ch in 0..CHANNELS {
        for v in &mut data[ch * n..(ch + 1) * n] {
            *v += -300.0 + 20.0 * ch as f32;
        }
    }
    let layout = probe();
    for (t, ch) in spike_times() {
        let p = layout.contacts[ch].position;
        for other in 0..CHANNELS {
            let d = p.distance_to(&layout.contacts[other].position);
            let gain = (-d / 25.0).exp();
            if gain < 0.05 {
                continue;
            }
            for k in 0..40usize {
                let x = k as f32 - 12.0;
                let w = -150.0 * (-0.5 * (x / 2.5).powi(2)).exp() + 40.0 * (-0.5 * ((x - 9.0) / 5.0).powi(2)).exp();
                data[other * n + t - 12 + k] += gain * w;
            }
        }
    }
    // Bursts on channel 3 straddling 1 s boundaries: troughs at −10, +10 and +25 samples, the middle
    // one deepest. Within the refractory period the deepest wins (locally exclusive), so only the
    // middle one stays — and a window split anywhere in the burst must decide the same.
    for edge in burst_edges() {
        for (dt, amp) in [(-10isize, -110.0f32), (10, -160.0), (25, -100.0)] {
            let t = (edge as isize + dt) as usize;
            for k in 0..9usize {
                let x = k as f32 - 4.0;
                data[3 * n + t - 4 + k] += amp * (-0.5 * (x / 1.2).powi(2)).exp();
            }
        }
    }
    MemoryRecording::new("synthetic", data, CHANNELS, FS).unwrap()
}

/// The first compiled-in runtime (the library never chooses one itself).
fn default_target() -> dspk_ops::base::ComputeTarget {
    dspk_ops::base::ComputeTarget::for_tests().into_iter().next().expect("no CubeCL runtime compiled in")
}

fn pipeline() -> Pipeline {
    Pipeline::with_stages(vec![PipelineStage::bandpass(300.0, 6000.0)])
}

fn config(batch_sec: f64) -> StreamingDetectionConfig {
    StreamingDetectionConfig { batch_duration_sec: batch_sec, spatial_radius_um: 40.0, ..Default::default() }
}

fn key(spikes: &[DeduplicatedSpike]) -> Vec<(u64, usize, Vec<usize>)> {
    spikes.iter().map(|s| (s.sample_index, s.primary_channel, s.participating_channels.clone())).collect()
}

/// Filter the whole recording in one chunk (on the first test runtime), detect and deduplicate on
/// the host.
fn whole_recording(rec: &MemoryRecording, cfg: &StreamingDetectionConfig) -> Vec<DeduplicatedSpike> {
    let n = rec.info().samples as usize;
    let client = default_target().client().expect("compiled-in runtime");
    let mut ws = PipelineWorkspace::new(client, pipeline(), CHANNELS, n, FS).unwrap();
    let halos = cfg.compute_halos(FS, &pipeline()).unwrap();
    let sigmas = calibrate_noise(rec, &mut ws, cfg, halos).unwrap();
    let mut filtered = vec![0.0; rec.data().len()];
    ws.process_chunk(rec.data(), n, &mut filtered);
    let range = cfg.detection_range(FS, n as u64);
    let crossings: Vec<_> =
        detect_spikes_threshold_with_sigma(&filtered, CHANNELS, n, &sigmas, FS, &cfg.threshold_detector())
            .into_iter()
            .filter(|s| range.contains(&s.sample_index))
            .collect();
    deduplicate_spikes_spatial(&crossings, &probe(), cfg.spatial_radius_um, cfg.refractory_samples(FS) as u64)
}

#[test]
fn spikes_are_identical_for_any_batch_size_and_whole_recording() {
    let rec = recording();
    let layout = probe();
    let injected = spike_times().len();

    let reference = whole_recording(&rec, &config(10.0));
    assert!(reference.len() >= injected, "reference found {} of {injected} spikes", reference.len());

    let mut templates = Vec::new();
    for batch in [1.0, 3.7, 10.0] {
        let result =
            StreamingDetector::new(config(batch)).run_with(default_target(), &rec, &pipeline(), &layout).unwrap();
        assert_eq!(key(&result.spikes), key(&reference), "batch {batch} s differs from the whole-recording run");
        for (a, b) in result.spikes.iter().zip(&reference) {
            assert!(
                (a.peak_amplitude_uv - b.peak_amplitude_uv).abs() < 0.05,
                "amplitude differs at {}",
                a.sample_index
            );
        }
        templates.push(result.channel_templates);
    }
    for other in &templates[1..] {
        for (a, b) in templates[0].iter().zip(other) {
            match (a, b) {
                (Some(a), Some(b)) => {
                    let err = a.mean.iter().zip(&b.mean).fold(0.0f32, |m, (x, y)| m.max((x - y).abs()));
                    assert!(err < 0.05, "template mean differs by {err} µV");
                }
                (None, None) => {}
                _ => panic!("template present for one batch size only"),
            }
        }
    }

    // Bursts: decided as in one pass, whatever the window split (compared above); the deepest wins.
    for edge in burst_edges() {
        let hits: Vec<i64> = reference
            .iter()
            .filter(|s| s.primary_channel == 3 && s.sample_index.abs_diff(edge as u64) < 60)
            .map(|s| s.sample_index as i64 - edge as i64)
            .collect();
        assert!(hits.len() == 1 && (hits[0] - 10).abs() <= 3, "burst at {edge}: {hits:?}");
    }

    // Every injected spike is found once, on its own channel.
    for (t, ch) in spike_times() {
        let hits: Vec<_> = reference.iter().filter(|s| s.sample_index.abs_diff(t as u64) <= 3).collect();
        assert_eq!(hits.len(), 1, "spike at {t} found {} times", hits.len());
        assert_eq!(hits[0].primary_channel, ch, "spike at {t}");
    }
}

/// Every spike is located (centre of mass of its snippet's heights over its neighbours): the same
/// for any batch size, near its primary channel, carried into the sorting; `locate: false` leaves
/// them unknown.
#[test]
fn spikes_are_located_whatever_the_batch_size() {
    let rec = recording();
    let layout = probe();
    let runs: Vec<_> = [1.0, 10.0]
        .iter()
        .map(|&b| StreamingDetector::new(config(b)).run_with(default_target(), &rec, &pipeline(), &layout).unwrap())
        .collect();
    for r in &runs {
        assert_eq!(r.spike_locations_um.len(), r.spikes.len());
        for (s, p) in r.spikes.iter().zip(&r.spike_locations_um) {
            assert!(p.iter().all(|v| v.is_finite()), "spike at {} not located", s.sample_index);
            let site = layout.get_site(s.primary_channel).unwrap().position;
            let d = ((p[0] - site.x_um).powi(2) + (p[1] - site.y_um).powi(2)).sqrt();
            assert!(d < 40.0, "spike at {} placed {d:.0} µm from its channel", s.sample_index);
        }
    }
    for (a, b) in runs[0].spike_locations_um.iter().zip(&runs[1].spike_locations_um) {
        assert!((0..3).all(|i| (a[i] - b[i]).abs() < 0.5), "{a:?} vs {b:?}");
    }
    let sorting = runs[0].to_sorting_output("test", Some(layout.clone()));
    let (_, _, _, locations) = sorting.flattened_spikes();
    assert!(locations.iter().all(|p| p.iter().all(|v| v.is_finite())), "locations reach the sorting");
    let off = StreamingDetectionConfig { locate: false, ..config(10.0) };
    assert!(
        StreamingDetector::new(off)
            .run_with(default_target(), &rec, &pipeline(), &layout)
            .unwrap()
            .spike_locations_um
            .is_empty()
    );
}

#[test]
fn every_runtime_returns_the_same_spikes() {
    use dspk_ops::base::ComputeTarget;
    let rec = recording();
    let reference = whole_recording(&rec, &config(10.0));
    for target in ComputeTarget::for_tests() {
        let result = StreamingDetector::new(config(3.7)).run_with(target, &rec, &pipeline(), &probe()).unwrap();
        assert_eq!(key(&result.spikes), key(&reference), "{target}");
    }
}

/// µV per stored step of the int16 test recording.
const I16_GAIN: f32 = 0.25;

/// int16 recording ([`I16_GAIN`] µV per unit, per-channel offsets) with native stored reads.
struct I16Recording {
    info: dspk_ops::base::RecordingInfo,
    data: Vec<i16>,
}

impl I16Recording {
    fn from(rec: &MemoryRecording) -> Self {
        let n = rec.info().samples as usize;
        let mut values = vec![0.0f32; CHANNELS * n];
        rec.read(&(0..CHANNELS).collect::<Vec<_>>(), 0..n as u64, &mut values).unwrap();
        let offsets: Vec<f32> = (0..CHANNELS).map(|c| -300.0 + 20.0 * c as f32).collect();
        let data = values.iter().enumerate().map(|(i, v)| ((v - offsets[i / n]) / I16_GAIN).round() as i16).collect();
        let mut info = dspk_ops::base::RecordingInfo::new(
            "i16",
            CHANNELS,
            n as u64,
            dspk_ops::base::SampleRate::new(FS).unwrap(),
            dspk_ops::base::SampleFormat::I16,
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
    fn read(
        &self,
        channels: &[usize],
        samples: std::ops::Range<u64>,
        out: &mut [f32],
    ) -> dspk_ops::base::DspResult<()> {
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
    fn read_stored(
        &self,
        channels: &[usize],
        samples: std::ops::Range<u64>,
        out: &mut [u8],
    ) -> dspk_ops::base::DspResult<()> {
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

/// The same recording without stored reads (forces the f32 upload path).
struct F32Only<'a>(&'a I16Recording);

impl RecordingSource for F32Only<'_> {
    fn info(&self) -> &dspk_ops::base::RecordingInfo {
        self.0.info()
    }
    fn read(
        &self,
        channels: &[usize],
        samples: std::ops::Range<u64>,
        out: &mut [f32],
    ) -> dspk_ops::base::DspResult<()> {
        self.0.read(channels, samples, out)
    }
}

#[test]
fn stored_int16_upload_gives_the_same_spikes_as_f32_upload() {
    use dspk_ops::base::ComputeTarget;
    let rec = I16Recording::from(&recording());
    assert!(F32Only(&rec).read_stored(&[0], 0..1, &mut [0u8; 2]).is_err(), "wrapper has no stored reads");
    for target in ComputeTarget::for_tests() {
        let runner = StreamingDetector::new(config(3.7));
        let stored = runner.run_with(target, &rec, &pipeline(), &probe()).unwrap();
        let f32_path = runner.run_with(target, &F32Only(&rec), &pipeline(), &probe()).unwrap();
        assert!(!stored.spikes.is_empty());
        assert_eq!(key(&stored.spikes), key(&f32_path.spikes), "{target}");
    }
}
