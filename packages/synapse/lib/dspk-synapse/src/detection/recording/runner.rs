//! Spike detection over a whole recording (out of core, not real time), as a sink of dspk-ops'
//! window runner ([`dspk_ops::stages::walk`](mod@dspk_ops::stages::walk)): `RecordingSource` → `ChainWorkspace` filtering in
//! halo windows → device threshold detection → exact streaming deduplication → device snippet
//! extraction → per-channel templates (`TemplateAccumulator`). No clustering: templates and
//! spike lists are per primary channel.

use std::ops::Range;

use cubecl::CubeElement;
use cubecl::prelude::Client;
use cubecl::server::Handle;
use dspk_ops::base::compute::{ComputeTarget, ComputeTask};

use crate::probe::{SensorLayout, precompute_knn_table};
use dspk_ops::base::{DspError, DspResult, HaloWindow, RecordingSource};
use dspk_ops::math::execute_channel_noise_std;
use dspk_ops::stages::walk::{schedule, walk, walk_scaled};
use dspk_ops::stages::{ChainWorkspace, StageChain};

use super::config::StreamingDetectionConfig;
use crate::detection::{SpikeSpacing, StreamingDedup, detection_heights, execute_detect_spikes_in_vram};
use crate::extraction::{execute_extract_sinc_in_vram, extraction_margin};
use crate::spatial::localize_spike_center_of_mass;
use crate::templates::TemplateAccumulator;
use crate::types::{DeduplicatedSpike, SortedUnit, SortingOutput, WaveformTemplate};
use dspk_ops::events::average::{execute_reduce_templates_in_vram, execute_snippet_peak_to_peak};

/// Exponent of the peak-to-peak heights in the centre of mass that locates each spike (1: the
/// heights themselves, as `CenterOfMassLocalizer`'s default).
pub const LOCATION_POWER: f32 = 1.0;

/// Result of running out-of-core threshold spike sorting over a recording.
#[derive(Debug, Clone)]
pub struct StreamingDetectionResult {
    /// Number of channels in the recording.
    pub channels: usize,
    /// Total samples processed across the recording.
    pub total_samples: u64,
    /// Sampling rate in Hz.
    pub sample_rate_hz: f64,
    /// Computed `(left_halo, right_halo)` in samples used during chunked streaming.
    pub halos: (u64, u64),
    /// Calibrated Quiroga MAD noise floor ($\sigma_n$ in $\mu\text{V}$) per channel.
    pub channel_sigmas_uv: Vec<f32>,
    /// Total raw threshold crossings across all channels before spatial deduplication.
    pub total_raw_crossings: u64,
    /// Total spatially deduplicated spikes across the recording.
    pub total_dedup_spikes: u64,
    /// Deduplicated spike count per primary channel.
    pub channel_spike_counts: Vec<u64>,
    /// Online Welford-accumulated waveform template (`mean` $\pm$ `std`) per primary channel.
    pub channel_templates: Vec<Option<WaveformTemplate>>,
    /// Deduplicated spike events with global `sample_index` across the recording.
    pub spikes: Vec<DeduplicatedSpike>,
    /// Location of each spike of `spikes` (µm, centre of mass over its K neighbours); empty when
    /// not located (`StreamingDetectionConfig::locate`).
    pub spike_locations_um: Vec<[f32; 3]>,
}

impl StreamingDetectionResult {
    /// This result as a [`SortingOutput`] with **one unit per primary channel** that has spikes
    /// (a channel-level summary, not a spike sorting: unit metrics describe channels).
    pub fn to_sorting_output(&self, sorter_name: impl Into<String>, probe: Option<SensorLayout>) -> SortingOutput {
        let mut per_ch_samples: Vec<Vec<u64>> = vec![Vec::new(); self.channels];
        let mut per_ch_amps: Vec<Vec<f32>> = vec![Vec::new(); self.channels];
        let mut per_ch_locs: Vec<Vec<[f32; 3]>> = vec![Vec::new(); self.channels];
        let located = self.spike_locations_um.len() == self.spikes.len();
        for (i, s) in self.spikes.iter().enumerate() {
            if s.primary_channel < self.channels {
                per_ch_samples[s.primary_channel].push(s.sample_index);
                per_ch_amps[s.primary_channel].push(s.peak_amplitude_uv);
                if located {
                    per_ch_locs[s.primary_channel].push(self.spike_locations_um[i]);
                }
            }
        }

        let mut units = Vec::new();
        for ch in 0..self.channels {
            if per_ch_samples[ch].is_empty() {
                continue;
            }
            let template = self.channel_templates.get(ch).and_then(|t| t.clone());
            // No calibrated σ (not expected): NaN rather than an invented noise level
            let noise_sd = self.channel_sigmas_uv.get(ch).copied().unwrap_or(f32::NAN);
            units.push(SortedUnit::from_spikes(
                ch,
                ch,
                std::mem::take(&mut per_ch_samples[ch]),
                std::mem::take(&mut per_ch_amps[ch]),
                std::mem::take(&mut per_ch_locs[ch]),
                template,
                self.sample_rate_hz,
                self.total_samples,
                noise_sd,
            ));
        }

        SortingOutput::new(sorter_name, self.sample_rate_hz, self.total_samples, probe, units, None)
    }
}

/// Out-of-core streaming spike detector with per-channel templates (see the module docs).
pub struct StreamingDetector {
    config: StreamingDetectionConfig,
}

impl StreamingDetector {
    pub fn new(config: StreamingDetectionConfig) -> Self {
        Self { config }
    }

    /// Streams `source` out-of-core on `target`.
    ///
    /// # Errors
    ///
    /// [`DspError::ComputeError`] when `target` is not available; otherwise as [`Self::run_on`].
    pub fn run_with(
        &self,
        target: ComputeTarget,
        source: &dyn RecordingSource,
        pipeline: &StageChain,
        probe: &SensorLayout,
    ) -> DspResult<StreamingDetectionResult> {
        struct Task<'a> {
            runner: &'a StreamingDetector,
            source: &'a dyn RecordingSource,
            pipeline: &'a StageChain,
            probe: &'a SensorLayout,
        }
        impl ComputeTask for Task<'_> {
            type Output = DspResult<StreamingDetectionResult>;
            fn run(self, client: Client) -> Self::Output {
                self.runner.run_on(client, self.source, self.pipeline, self.probe)
            }
        }
        target.run(Task { runner: self, source, pipeline, probe }).map_err(|e| DspError::ComputeError(e.to_string()))?
    }

    /// Streams `source` out-of-core in halo-padded batches using double-buffered I/O prefetching
    /// and a persistent `ChainWorkspace` on `client`'s runtime, returning global spikes and
    /// per-channel templates.
    ///
    /// # Errors
    ///
    /// When the pipeline is invalid at the recording's rate, or reading `source` fails.
    pub fn run_on(
        &self,
        client: Client,
        source: &dyn RecordingSource,
        pipeline: &StageChain,
        probe: &SensorLayout,
    ) -> DspResult<StreamingDetectionResult> {
        let info = source.info();
        let channels = info.channel_count();
        let total_samples = info.samples;
        let fs = info.sample_rate_hz();

        let (left_halo, right_halo) = self.config.compute_halos(fs, pipeline)?;
        let batch_samples = self.config.batch_samples(fs);
        let refrac_samples = self.config.refractory_samples(fs);
        let pre_samples = self.config.pre_samples(fs);
        let post_samples = self.config.post_samples(fs);
        let snippet_samples = pre_samples + post_samples;
        let k_neighbors = self.config.k_neighbors.clamp(1, channels.max(1));

        let schedule = schedule(total_samples, batch_samples, (left_halo, right_halo));

        let mut workspace =
            ChainWorkspace::new(client, pipeline.clone(), channels, schedule.max_read_samples().max(1), fs)?;

        // Phase 1: Calibrate fixed per-channel noise floor (sigma_n) from chunks spread over the recording
        let channel_sigmas_uv = calibrate_noise(source, &mut workspace, &self.config, (left_halo, right_halo))?;

        // Pre-upload per-channel detection heights and K-nearest neighbor table to VRAM once
        let heights = detection_heights(&channel_sigmas_uv, self.config.threshold_factor);
        let heights_handle = workspace.client().create_from_slice(f32::as_bytes(&heights));
        let spacing = SpikeSpacing { refractory_samples: refrac_samples, rule: self.config.distance_rule };
        let knn_table = precompute_knn_table(probe, channels, k_neighbors);
        let knn_handle = workspace.client().create_from_slice(u32::as_bytes(&knn_table));

        let accumulators = (0..channels)
            .map(|ch| {
                let ids = knn_table[ch * k_neighbors..(ch + 1) * k_neighbors].iter().map(|&c| c as usize).collect();
                TemplateAccumulator::new(ids, snippet_samples)
            })
            .collect();
        // Detection looks `spacing.distance()` samples past each window's own range (exact
        // streaming with `DistanceRule::LocallyExclusive`); the halos cover it
        let margin = extraction_margin(self.config.apply_sinc_shift);
        debug_assert!(left_halo as usize >= refrac_samples + pre_samples + margin);
        debug_assert!(right_halo as usize >= spacing.distance());

        let mut sink = DetectionSink {
            client: workspace.client().clone(),
            config: &self.config,
            probe,
            total_samples,
            detect_range: self.config.detection_range(fs, total_samples),
            heights: heights_handle,
            spacing,
            knn_table,
            knn: knn_handle,
            channels,
            k_neighbors,
            pre_samples,
            post_samples,
            dedup: StreamingDedup::new(probe, self.config.spatial_radius_um, refrac_samples as u64),
            accumulators,
            channel_spike_counts: vec![0u64; channels],
            total_raw_crossings: 0,
            total_dedup_spikes: 0,
            spikes: Vec::new(),
            locations: Vec::new(),
        };

        // Phase 2: dspk-ops' walk filters each window on the device (stored integers scaled there),
        // then the sink detects in it
        walk(source, &mut workspace, schedule.windows(), &mut |window: &HaloWindow, filtered: Handle| {
            sink.window(window, filtered)
        })?;

        Ok(StreamingDetectionResult {
            channels,
            total_samples,
            sample_rate_hz: fs,
            halos: (left_halo, right_halo),
            channel_sigmas_uv,
            total_raw_crossings: sink.total_raw_crossings,
            total_dedup_spikes: sink.total_dedup_spikes,
            channel_spike_counts: sink.channel_spike_counts,
            channel_templates: sink.accumulators.iter().map(|a| a.finalize()).collect(),
            spikes: sink.spikes,
            spike_locations_um: sink.locations,
        })
    }
}

/// What a detection pass does with each filtered window: detect, deduplicate, extract and locate,
/// record.
struct DetectionSink<'a> {
    client: Client,
    config: &'a StreamingDetectionConfig,
    probe: &'a SensorLayout,
    total_samples: u64,
    /// Where a full snippet (plus sinc taps) can be cut from the recording.
    detect_range: Range<u64>,
    /// Per-channel detection heights, on the device.
    heights: Handle,
    spacing: SpikeSpacing,
    /// Each channel's `k_neighbors` nearest channels, here and on the device.
    knn_table: Vec<u32>,
    knn: Handle,
    channels: usize,
    k_neighbors: usize,
    pre_samples: usize,
    post_samples: usize,
    dedup: StreamingDedup,
    accumulators: Vec<TemplateAccumulator>,
    channel_spike_counts: Vec<u64>,
    total_raw_crossings: u64,
    total_dedup_spikes: u64,
    spikes: Vec<DeduplicatedSpike>,
    locations: Vec<[f32; 3]>,
}

impl DetectionSink<'_> {
    fn window(&mut self, window: &HaloWindow, filtered: Handle) -> DspResult<()> {
        let spikes = self.detect(window, &filtered);
        self.total_dedup_spikes += spikes.len() as u64;
        if !spikes.is_empty() {
            let locations = self.extract_and_locate(window, &filtered, &spikes);
            self.record(spikes, locations);
        }
        Ok(())
    }

    /// Threshold crossings in the window's share of the detection range (spacing decided with the
    /// neighbouring samples of the halo), then the spatial deduplication of every crossing whose
    /// ±refractory neighbourhood is complete.
    fn detect(&mut self, window: &HaloWindow, filtered: &Handle) -> Vec<DeduplicatedSpike> {
        let read_start = window.read_global.start;
        let start = window.valid_global.start.max(self.detect_range.start);
        let end = window.valid_global.end.min(self.detect_range.end);
        if start < end {
            let local = |g: u64| (g - read_start) as usize;
            let crossings = execute_detect_spikes_in_vram(
                &self.client,
                filtered,
                &self.heights,
                self.channels,
                window.read_len(),
                local(start)..local(end),
                read_start,
                self.config.polarity,
                self.spacing,
            );
            self.total_raw_crossings += crossings.len() as u64;
            self.dedup.push(&crossings);
        }
        if window.valid_global.end >= self.total_samples {
            self.dedup.finish()
        } else {
            self.dedup.finalize_before(window.valid_global.end)
        }
    }

    /// Extracts the spikes' Blackman-Harris sinc-realigned snippets on the device and merges their
    /// moments into the channels' templates. The spikes' locations from their snippets' heights
    /// (NaN: not extracted), when the config asks for them.
    fn extract_and_locate(
        &mut self,
        window: &HaloWindow,
        filtered: &Handle,
        spikes: &[DeduplicatedSpike],
    ) -> Vec<[f32; 3]> {
        let (channels, k) = (self.channels, self.k_neighbors);
        let snippet_samples = self.pre_samples + self.post_samples;
        let read_start = window.read_global.start;
        let local: Vec<DeduplicatedSpike> = spikes
            .iter()
            .map(|d| DeduplicatedSpike { sample_index: d.sample_index - read_start, ..d.clone() })
            .collect();
        let mut locations = vec![[f32::NAN; 3]; if self.config.locate { spikes.len() } else { 0 }];
        let Some(extracted) = execute_extract_sinc_in_vram::<f32>(
            &self.client,
            filtered,
            &self.knn,
            channels,
            window.read_len(),
            &local,
            k,
            self.pre_samples,
            self.post_samples,
            self.config.apply_sinc_shift,
        ) else {
            return locations;
        };
        debug_assert_eq!(extracted.dropped, 0, "finalized spikes lie inside the window");
        if self.config.locate {
            let ptp = execute_snippet_peak_to_peak(
                &self.client,
                &extracted.snippets,
                extracted.kept.len(),
                k,
                snippet_samples,
            );
            for (row, (&spike, &primary)) in extracted.kept.iter().zip(&extracted.primaries).enumerate() {
                let p = primary as usize;
                let ids: Vec<usize> = self.knn_table[p * k..(p + 1) * k].iter().map(|&c| c as usize).collect();
                locations[spike] =
                    localize_spike_center_of_mass(&ids, &ptp[row * k..(row + 1) * k], self.probe, LOCATION_POWER);
            }
        }
        let batch = execute_reduce_templates_in_vram(
            &self.client,
            &extracted.snippets,
            &extracted.primaries,
            channels,
            k,
            snippet_samples,
        );
        // Batch moments into the online Welford/Chan accumulators, in O(1) memory
        let elems = k * snippet_samples;
        for (ch, acc) in self.accumulators.iter_mut().enumerate() {
            let count = batch.counts.get(ch).copied().unwrap_or(0) as u64;
            if count > 0 {
                let at = ch * elems..(ch + 1) * elems;
                acc.merge_batch(count, &batch.mean[at.clone()], &batch.m2[at]);
            }
        }
        locations
    }

    /// Adds the spikes (recording samples) and their locations to the result.
    fn record(&mut self, spikes: Vec<DeduplicatedSpike>, locations: Vec<[f32; 3]>) {
        self.locations.extend(locations);
        for d in spikes {
            if d.primary_channel < self.channels {
                self.channel_spike_counts[d.primary_channel] += 1;
            }
            self.spikes.push(d);
        }
    }
}

/// Per-channel noise floor σ (Quiroga MAD) as the median over `config.calibration_chunks` chunks
/// spread evenly across the recording (total `config.calibration_duration_sec`). Each chunk is
/// filtered with `halos` of context so its interior is settled. Independent of the batch size.
///
/// # Errors
///
/// When reading `source` fails.
pub fn calibrate_noise(
    source: &dyn RecordingSource,
    workspace: &mut ChainWorkspace,
    config: &StreamingDetectionConfig,
    halos: (u64, u64),
) -> DspResult<Vec<f32>> {
    let info = source.info();
    let (channels, total, fs) = (info.channel_count(), info.samples, info.sample_rate_hz());
    let mut per_chunk: Vec<Vec<f32>> = vec![Vec::new(); channels];
    let windows = config.calibration_windows(fs, total, halos);
    let client = workspace.client().clone();
    walk_scaled(source, workspace, &windows, &mut |window: &HaloWindow, filt: Handle| {
        // The filtered chunk stays on the device; only one σ per channel is downloaded
        let sigmas =
            execute_channel_noise_std::<f32>(&client, &filt, channels, window.read_len(), window.valid_local.clone());
        for (acc, sigma) in per_chunk.iter_mut().zip(sigmas) {
            acc.push(sigma as f32);
        }
        Ok(())
    })?;

    Ok(per_chunk
        .into_iter()
        .map(|mut v| {
            if v.is_empty() {
                return 0.0;
            }
            v.sort_by(f32::total_cmp);
            let m = v.len() / 2;
            if v.len() % 2 == 1 { v[m] } else { 0.5 * (v[m - 1] + v[m]) }
        })
        .collect())
}
