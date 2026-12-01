//! Templates built up from spikes as they arrive, in bounded memory (Welford's running mean and
//! variance): [`TemplateAccumulator`] on the host, from snippets; [`UnitTemplateAccumulator`] on the
//! device, every unit's template read straight from recording windows.

use dspk_ops::math::RunningMoments;

use crate::types::{TEMPLATE_STD_DDOF, WaveformSnippet, WaveformTemplate};

/// Per-channel / per-unit online accumulator of a waveform template's mean and standard deviation
/// ([`dspk_ops::math::RunningMoments`]) across a stream of [`WaveformSnippet`]s and device-reduced
/// batches, without storing individual snippets.
#[derive(Debug, Clone)]
pub struct TemplateAccumulator {
    channel_ids: Vec<usize>,
    num_samples: usize,
    moments: RunningMoments,
}

impl TemplateAccumulator {
    /// Creates a new accumulator for snippets of shape `[channel_ids.len(), num_samples]` whose
    /// rows lie on recording channels `channel_ids`.
    pub fn new(channel_ids: Vec<usize>, num_samples: usize) -> Self {
        let moments = RunningMoments::new(channel_ids.len() * num_samples);
        Self { channel_ids, num_samples, moments }
    }

    /// Number of waveforms accumulated so far.
    #[inline]
    pub fn count(&self) -> u64 {
        self.moments.count()
    }

    /// Adds one [`WaveformSnippet`] (ignored when its shape differs).
    pub fn update(&mut self, snippet: &WaveformSnippet) {
        if snippet.waveform.len() == self.moments.len() {
            self.moments.push(&snippet.waveform);
        }
    }

    /// Merges a device-reduced batch of `batch_count` waveforms given their per-sample `batch_mean`
    /// and second central moment `batch_m2` (ignored when the shape differs).
    pub fn merge_batch(&mut self, batch_count: u64, batch_mean: &[f32], batch_m2: &[f32]) {
        let len = self.moments.len();
        if batch_count == 0 || batch_mean.len() != len || batch_m2.len() != len {
            return;
        }
        let mean: Vec<f64> = batch_mean.iter().map(|&v| v as f64).collect();
        let m2: Vec<f64> = batch_m2.iter().map(|&v| v as f64).collect();
        self.moments.merge(batch_count, &mean, &m2);
    }

    /// The template so far (SD with [`TEMPLATE_STD_DDOF`]; `None` before the first waveform).
    pub fn finalize(&self) -> Option<WaveformTemplate> {
        if self.count() == 0 {
            return None;
        }
        let mean = self.moments.mean().iter().map(|&m| m as f32).collect();
        let std = self.moments.std(TEMPLATE_STD_DDOF).into_iter().map(|s| s as f32).collect();
        Some(WaveformTemplate::with_count(self.channel_ids.clone(), self.num_samples, self.count() as usize, mean, std))
    }
}

/// Every unit's waveform template from labelled peaks, accumulated over windows of a recording on
/// the device: for each `(unit, channel, sample)` the Welford mean and `M₂` of the unit's spikes,
/// read straight from the window (no snippets are cut). The state stays on the device between
/// windows (only the per-unit counts are on the host), and Welford's update continues across them,
/// so any split into windows gives the same templates. Dense: every channel.
pub struct UnitTemplateAccumulator {
    client: cubecl::prelude::Client,
    n_units: usize,
    channels: usize,
    n_before: usize,
    width: usize,
    counts: Vec<u32>,
    mean: cubecl::server::Handle,
    m2: cubecl::server::Handle,
}

impl UnitTemplateAccumulator {
    /// Templates of `n_units` units on `channels` channels, `width` samples starting `n_before`
    /// before each peak.
    pub fn new(
        client: &cubecl::prelude::Client,
        n_units: usize,
        channels: usize,
        n_before: usize,
        width: usize,
    ) -> Self {
        let len = n_units * channels * width;
        Self {
            client: client.clone(),
            n_units,
            channels,
            n_before,
            width,
            counts: vec![0; n_units],
            mean: dspk_ops::core::buffer::zeros::<f32>(client, len),
            m2: dspk_ops::core::buffer::zeros::<f32>(client, len),
        }
    }

    /// Adds the spikes of one window: `data` is `[channels, samples]` `f32` on the device, spike
    /// `i` at sample `peak_samples[i]` of it, of unit `labels[i]` (negative or ≥ `n_units`: left
    /// out). Callers leave `n_before` / `width − n_before` of margin (past the window, the edge
    /// sample is read).
    ///
    /// # Panics
    ///
    /// If `peak_samples` and `labels` differ in length.
    pub fn add(&mut self, data: &cubecl::server::Handle, samples: usize, peak_samples: &[u32], labels: &[i32]) {
        use cubecl::prelude::*;
        use dspk_ops::core::buffer;

        assert_eq!(peak_samples.len(), labels.len(), "one label per peak");
        let units = self.n_units;
        // Counting sort of the spikes by unit (spike order kept within a unit)
        let mut offsets = vec![0u32; units + 1];
        for &l in labels {
            if l >= 0 && (l as usize) < units {
                offsets[l as usize + 1] += 1;
            }
        }
        for u in 0..units {
            offsets[u + 1] += offsets[u];
        }
        if offsets[units] == 0 || self.channels == 0 || self.width == 0 {
            return;
        }
        let mut cursor = offsets.clone();
        let mut order = vec![0u32; offsets[units] as usize];
        for (i, &l) in labels.iter().enumerate() {
            if l >= 0 && (l as usize) < units {
                order[cursor[l as usize] as usize] = i as u32;
                cursor[l as usize] += 1;
            }
        }
        let client = &self.client;
        let total = units * self.channels * self.width;
        let geom = dspk_ops::base::compute::LaunchGeometry::elementwise(client, total);
        // SAFETY: every array is passed with the length it was created with
        unsafe {
            dspk_ops::events::average::grouped_welford_kernel::launch::<f32>(
                client,
                geom.cube_count,
                geom.cube_dim,
                BufferArg::from_raw_parts(data.clone(), self.channels * samples),
                BufferArg::from_raw_parts(buffer::upload(client, peak_samples), peak_samples.len()),
                BufferArg::from_raw_parts(buffer::upload(client, &order), order.len()),
                BufferArg::from_raw_parts(buffer::upload(client, &offsets), offsets.len()),
                BufferArg::from_raw_parts(buffer::upload(client, &self.counts), units),
                BufferArg::from_raw_parts(self.mean.clone(), total),
                BufferArg::from_raw_parts(self.m2.clone(), total),
                units as u32,
                self.channels as u32,
                samples as u32,
                self.n_before as u32,
                self.width as u32,
                true,
            );
        }
        for u in 0..units {
            self.counts[u] += offsets[u + 1] - offsets[u];
        }
    }

    /// Spikes accumulated per unit.
    pub fn counts(&self) -> &[u32] {
        &self.counts
    }

    /// The means on the device, `[units, channels, width]` `f32` (e.g. for template matching).
    pub fn device_mean(&self) -> &cubecl::server::Handle {
        &self.mean
    }

    /// Every unit's dense template (`channel_ids` `0..channels`, std with [`TEMPLATE_STD_DDOF`]),
    /// `None` for a unit without spikes. One download.
    pub fn templates(&self) -> Vec<Option<WaveformTemplate>> {
        use dspk_ops::core::buffer;

        let total = self.n_units * self.channels * self.width;
        let mean = buffer::download_prefix::<f32>(&self.client, self.mean.clone(), total);
        let m2 = buffer::download_prefix::<f32>(&self.client, self.m2.clone(), total);
        let per = self.channels * self.width;
        (0..self.n_units)
            .map(|u| {
                let n = self.counts[u] as u64;
                (n > 0).then(|| {
                    let denom = n.saturating_sub(TEMPLATE_STD_DDOF).max(1) as f32;
                    let std = m2[u * per..(u + 1) * per].iter().map(|&v| (v.max(0.0) / denom).sqrt()).collect();
                    WaveformTemplate::with_count(
                        (0..self.channels).collect(),
                        self.width,
                        n as usize,
                        mean[u * per..(u + 1) * per].to_vec(),
                        std,
                    )
                })
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metrics::compute_mean_template;

    #[test]
    fn test_welford_matches_batch_template_exactly() {
        let snippets = vec![
            WaveformSnippet {
                primary_channel: 0,
                center_sample: 100,
                subsample_offset: 0.0,
                channel_ids: vec![0, 1],
                num_samples: 3,
                waveform: vec![-10.0, -50.0, -5.0, -2.0, -12.0, -1.0],
            },
            WaveformSnippet {
                primary_channel: 0,
                center_sample: 200,
                subsample_offset: 0.0,
                channel_ids: vec![0, 1],
                num_samples: 3,
                waveform: vec![-14.0, -60.0, -9.0, -4.0, -16.0, -3.0],
            },
            WaveformSnippet {
                primary_channel: 0,
                center_sample: 300,
                subsample_offset: 0.0,
                channel_ids: vec![0, 1],
                num_samples: 3,
                waveform: vec![-12.0, -55.0, -7.0, -3.0, -14.0, -2.0],
            },
        ];

        let batch = compute_mean_template(&snippets).unwrap();
        let mut acc = TemplateAccumulator::new(vec![0, 1], 3);
        for s in &snippets {
            acc.update(s);
        }
        assert_eq!(acc.count(), 3);
        let online = acc.finalize().unwrap();

        for (a, b) in online.mean.iter().zip(batch.mean.iter()) {
            assert!((a - b).abs() < 1e-5, "mean mismatch: {a} vs {b}");
        }
        for (a, b) in online.std.iter().zip(batch.std.iter()) {
            assert!((a - b).abs() < 1e-5, "std mismatch: {a} vs {b}");
        }
    }

    use dspk_ops::base::compute::ComputeTarget;
    use dspk_ops::core::buffer;

    /// Two units with known shapes on 3 channels, plus small deterministic noise; spike times on a
    /// fixed grid. Returns `(data, samples, peak_samples, labels, shapes)`.
    fn recording() -> (Vec<f32>, usize, Vec<u32>, Vec<i32>, [Vec<f32>; 2]) {
        let (channels, samples, width, n_before) = (3usize, 40_000usize, 20usize, 5usize);
        let shapes = [
            (0..channels * width)
                .map(|i| {
                    let (c, t) = (i / width, i % width);
                    -(10.0 - 3.0 * c as f32) * (-0.5 * ((t as f32 - 5.0) / 2.0).powi(2)).exp()
                })
                .collect::<Vec<f32>>(),
            (0..channels * width)
                .map(|i| {
                    let (c, t) = (i / width, i % width);
                    4.0 * (c as f32 + 1.0) * (-0.5 * ((t as f32 - 8.0) / 3.0).powi(2)).exp()
                })
                .collect::<Vec<f32>>(),
        ];
        let mut data: Vec<f32> = (0..channels * samples).map(|i| ((i * 7919 % 101) as f32 - 50.0) / 500.0).collect();
        let (mut peaks, mut labels) = (Vec::new(), Vec::new());
        for k in 0..300 {
            let t0 = 100 + k * 120;
            let u = k % 3; // 2 = unassigned (label −1): adds signal but not to a template
            let shape: Vec<f32> = if u < 2 { shapes[u].clone() } else { shapes[0].iter().map(|v| v * 5.0).collect() };
            for c in 0..channels {
                for t in 0..width {
                    data[c * samples + t0 + t] += shape[c * width + t];
                }
            }
            peaks.push((t0 + n_before) as u32);
            labels.push(if u < 2 { u as i32 } else { -1 });
        }
        (data, samples, peaks, labels, shapes)
    }

    #[test]
    fn templates_recover_the_units_and_ignore_unassigned_spikes() {
        let Ok(target) = ComputeTarget::from_env() else { return };
        let client = target.client().unwrap();
        let (data, samples, peaks, labels, shapes) = recording();
        let handle = buffer::upload(&client, &data);
        let mut acc = UnitTemplateAccumulator::new(&client, 2, 3, 5, 20);
        acc.add(&handle, samples, &peaks, &labels);
        assert_eq!(acc.counts(), &[100, 100]);
        let t = acc.templates();
        for u in 0..2 {
            let tmpl = t[u].as_ref().unwrap();
            assert_eq!((tmpl.count, tmpl.channel_ids.len(), tmpl.num_samples), (100, 3, 20));
            let err = tmpl.mean.iter().zip(&shapes[u]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(err < 0.05, "unit {u}: max error {err}");
            assert!(tmpl.std.iter().all(|&s| s < 0.2), "unit {u}: std is the noise only");
        }
    }

    /// Splitting the spikes into windows gives the same templates as one window.
    #[test]
    fn windows_add_up_to_the_whole() {
        let Ok(target) = ComputeTarget::from_env() else { return };
        let client = target.client().unwrap();
        let (data, samples, peaks, labels, _) = recording();
        let handle = buffer::upload(&client, &data);
        let mut whole = UnitTemplateAccumulator::new(&client, 2, 3, 5, 20);
        whole.add(&handle, samples, &peaks, &labels);
        let mut parts = UnitTemplateAccumulator::new(&client, 2, 3, 5, 20);
        let half = peaks.len() / 2;
        parts.add(&handle, samples, &peaks[..half], &labels[..half]);
        parts.add(&handle, samples, &peaks[half..], &labels[half..]);
        let (a, b) = (whole.templates(), parts.templates());
        for u in 0..2 {
            let (a, b) = (a[u].as_ref().unwrap(), b[u].as_ref().unwrap());
            assert_eq!(a.count, b.count);
            assert!(a.mean.iter().zip(&b.mean).all(|(x, y)| (x - y).abs() < 1e-5));
            assert!(a.std.iter().zip(&b.std).all(|(x, y)| (x - y).abs() < 1e-4));
        }
        // A unit without spikes has no template
        let empty = UnitTemplateAccumulator::new(&client, 3, 3, 5, 20);
        assert!(empty.templates().iter().all(Option::is_none));
    }
}
