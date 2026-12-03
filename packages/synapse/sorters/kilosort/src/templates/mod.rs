//! Kilosort4 universal templates: the single-channel temporal basis `wPCA` (`[n_pcs, nt]`) and the
//! universal templates `wTEMP` (`[n_templates, nt]`), learned from the recording
//! ([`learn_universal_templates`], Kilosort4's default) or loaded from Kilosort4's predefined
//! `wTEMP.npz` ([`UniversalTemplates::from_npz`]).
//!
//! Learning, as upstream (`spikedetect.extract_wPCA_wTEMP`): isolated single-channel threshold
//! crossings of the whitened data → clips scaled ([`ClipScaling`]: each to unit norm in Kilosort4,
//! one common factor in EMUsort's fork) → `wPCA` = top right singular vectors of the clip matrix →
//! (optionally, EMUsort) HDBSCAN outlier removal → `wTEMP` = k-means centres, rows L2-normalized.

use std::path::Path;

use cubecl::prelude::*;
use dspk::io::container::npy::read_npz;
use dspk_ops::base::{DspError, DspResult};
use dspk_ops::linalg::{EigenOptions, SecondMomentAccumulator, symmetric_eigen};
use dspk_synapse::clustering::{
    DevicePoints, EMeansInit, EMeansOptions, HdbscanOptions, KMeansOptions, cluster_hdbscan_progress_total,
    execute_emeans_with_progress, execute_hdbscan_with_progress, execute_kmeans_with_progress,
};

/// Half-window of the local-maximum test of clip detection: ±4 channel indices × ±5 samples
/// (upstream `loc_range = [4, 5]` over `[channels, samples]`, in Kilosort4 and EMUsort's fork).
pub const CLIP_LOCAL_CHANNELS: usize = 4;
pub const CLIP_LOCAL_SAMPLES: usize = 5;
/// Isolation window: no other peak within ±6 channel indices × ±`nt / 2` samples.
pub const CLIP_ISOLATION_CHANNELS: usize = 6;
/// Most clips gathered for learning.
pub const MAX_CLIPS: usize = 500_000;

/// `wPCA` and `wTEMP`, both `[rows, nt]` row-major.
#[derive(Debug, Clone, PartialEq)]
pub struct UniversalTemplates {
    pub nt: usize,
    pub n_pcs: usize,
    pub n_templates: usize,
    pub wpca: Vec<f32>,
    pub wtemp: Vec<f32>,
}

impl UniversalTemplates {
    /// Kilosort4's predefined `wTEMP.npz` (arrays `wPCA`, `wTEMP`; `wPCA` is stored in Fortran
    /// order, which the reader converts).
    pub fn from_npz(path: &Path) -> DspResult<Self> {
        let arrays = read_npz::<f32>(path)?;
        let get = |name: &str| {
            arrays
                .get(name)
                .ok_or_else(|| DspError::UnsupportedFormat(format!("{}: no array '{name}'", path.display())))
        };
        let (wpca, wtemp) = (get("wPCA")?, get("wTEMP")?);
        let (Ok([n_pcs, nt]), Ok([n_templates, nt_t])) = (wpca.dims::<2>(path), wtemp.dims::<2>(path)) else {
            return Err(DspError::UnsupportedFormat(format!("{}: wPCA / wTEMP must be 2-D", path.display())));
        };
        if nt != nt_t {
            return Err(DspError::UnsupportedFormat(format!(
                "{}: wPCA has {nt} samples, wTEMP {nt_t}",
                path.display()
            )));
        }
        Ok(Self { nt, n_pcs, n_templates, wpca: wpca.data.clone(), wtemp: wtemp.data.clone() })
    }
}

/// How clips are found.
#[derive(Debug, Clone, PartialEq)]
pub struct ClipOptions {
    /// Samples per clip.
    pub nt: usize,
    /// Sample of the clip the peak sits at.
    pub nt0min: usize,
    /// Thresholds (whitened σ); the clips of all thresholds are pooled without duplicates.
    pub thresholds: Vec<f32>,
}

/// Isolated single-channel peaks of the whitened `[channels, samples]` batch `x` (channels in
/// probe order: neighbouring indices are neighbouring contacts), as `[n, nt]` clips appended to
/// `out` (until [`MAX_CLIPS`]). Returns the number added.
pub fn extract_clips(x: &[f32], channels: usize, samples: usize, opts: &ClipOptions, out: &mut Vec<f32>) -> usize {
    assert_eq!(x.len(), channels * samples);
    let nt = opts.nt;
    if samples < 2 * nt + 1 || nt == 0 {
        return 0;
    }
    let abs = |c: usize, t: usize| x[c * samples + t].abs();
    let window = |c: usize, t: usize, dc: usize, dt: usize| {
        let (c0, c1) = (c.saturating_sub(dc), (c + dc).min(channels - 1));
        let (t0, t1) = (t.saturating_sub(dt), (t + dt).min(samples - 1));
        (c0, c1, t0, t1)
    };
    let mut taken = std::collections::BTreeSet::new();
    let mut added = 0;
    for &th in &opts.thresholds {
        // Peaks: equal to the local max of |x| over ±4 channels × ±5 samples, above `th`
        let is_peak = |c: usize, t: usize| {
            let v = abs(c, t);
            if !(v > th) {
                return false;
            }
            let (c0, c1, t0, t1) = window(c, t, CLIP_LOCAL_CHANNELS, CLIP_LOCAL_SAMPLES);
            (c0..=c1).all(|cc| (t0..=t1).all(|tt| abs(cc, tt) <= v))
        };
        let peaks: Vec<(usize, usize)> = (0..channels)
            .flat_map(|c| (nt..samples - nt).map(move |t| (c, t)))
            .filter(|&(c, t)| is_peak(c, t))
            .collect();
        let peak_set: std::collections::BTreeSet<(usize, usize)> = peaks.iter().copied().collect();
        for &(c, t) in &peaks {
            // Isolated: the only peak within ±6 channels × ±nt/2 samples
            let (c0, c1, t0, t1) = window(c, t, CLIP_ISOLATION_CHANNELS, nt / 2);
            let others = peak_set
                .range((c0, t0)..=(c1, t1))
                .filter(|&&(cc, tt)| tt >= t0 && tt <= t1 && (cc, tt) != (c, t))
                .count();
            if others > 0 || !taken.insert((c, t)) || t < opts.nt0min || t - opts.nt0min + nt > samples {
                continue;
            }
            if out.len() / nt >= MAX_CLIPS {
                return added;
            }
            let start = c * samples + t - opts.nt0min;
            out.extend_from_slice(&x[start..start + nt]);
            added += 1;
        }
    }
    added
}

/// How clips are scaled before `wPCA` and k-means.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ClipScaling {
    /// Each clip to unit L2 norm: k-means groups clips by shape alone (Kilosort4,
    /// `clips /= (clips**2).sum(1)**.5`).
    #[default]
    PerClip,
    /// All clips by `1 / sqrt(std of the clip energies)`: relative amplitudes are kept, so k-means
    /// also separates sizes (EMUsort's fork, `clips /= (clips**2).sum(1).std()**.5`).
    Common,
}

/// How [`learn_universal_templates`] learns (Kilosort4's defaults, EMUsort's additions).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LearnOptions {
    pub n_pcs: usize,
    pub n_templates: usize,
    /// How the universal templates are clustered from the clips.
    pub clustering: TemplateClustering,
    pub clip_scaling: ClipScaling,
    /// EMUsort: HDBSCAN `min_cluster_size` for outlier removal before k-means (`None`: Kilosort4).
    pub outlier_min_cluster_size: Option<usize>,
    /// Seed of the k-means initialisations.
    pub seed: u64,
}

/// How the universal templates (`wTEMP`) are found among the clips.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum TemplateClustering {
    /// Lloyd's k-means, k-means++ seeded, 10 restarts (Kilosort4's `KMeans(n_init = 10)`).
    KMeans,
    /// e-means (mini-batch k-means with EMA centres and fitted step and batch laws), seeded by
    /// k-means++: with as few clusters as the universal templates, random starts can merge two.
    /// The default: 6–190× faster than k-means' 10 restarts, inertia within 0.21%.
    #[default]
    EMeans,
}

impl TemplateClustering {
    /// `kmeans` or `emeans`.
    pub fn parse(name: &str) -> Result<Self, String> {
        match name.trim().to_ascii_lowercase().as_str() {
            "kmeans" | "k-means" => Ok(Self::KMeans),
            "emeans" | "e-means" => Ok(Self::EMeans),
            other => Err(format!("unknown template clustering {other:?}: kmeans or emeans")),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::KMeans => "kmeans",
            Self::EMeans => "emeans",
        }
    }
}

/// Fewest clips HDBSCAN outlier removal is run on (EMUsort: `max(20, min_cluster_size)`).
const MIN_CLIPS_FOR_OUTLIERS: usize = 20;
/// k-means initialisations (`KMeans(n_init = 10)` upstream).
const KMEANS_N_INIT: usize = 10;

/// `wPCA` and `wTEMP` from `[n, nt]` clips (see the module docs), on `client`'s device: the
/// scaled clips are uploaded once; the Gram matrix, its eigendecomposition, HDBSCAN and k-means
/// all read that device copy (inliers are gathered on the device).
pub fn learn_universal_templates(
    client: &Client,
    clips: &[f32],
    nt: usize,
    opts: &LearnOptions,
) -> DspResult<UniversalTemplates> {
    learn_universal_templates_with_progress(client, clips, nt, opts, &mut |_, _| {})
}

/// [`learn_universal_templates`], calling `progress(done, total)` in steps: one for `wPCA`, one
/// per HDBSCAN launch (EMUsort's outlier removal), one per k-means restart.
pub fn learn_universal_templates_with_progress(
    client: &Client,
    clips: &[f32],
    nt: usize,
    opts: &LearnOptions,
    progress: &mut dyn FnMut(u64, u64),
) -> DspResult<UniversalTemplates> {
    let n = clips.len() / nt.max(1);
    if n < opts.n_templates.max(opts.n_pcs) || nt == 0 {
        return Err(DspError::InvalidConfig(format!(
            "{n} clips: too few to learn {} PCs and {} templates",
            opts.n_pcs, opts.n_templates
        )));
    }
    let outliers = opts.outlier_min_cluster_size.filter(|&mcs| n >= MIN_CLIPS_FOR_OUTLIERS.max(mcs));
    let hdbscan_steps = if outliers.is_some() { cluster_hdbscan_progress_total(n) } else { 0 };
    let total = 1 + hdbscan_steps + KMEANS_N_INIT as u64;
    progress(0, total);
    let scaled = scale_clips(clips, nt, opts.clip_scaling);
    let points = DevicePoints::upload(client, &scaled, n, nt);

    // wPCA: top right singular vectors (uncentred) = top eigenvectors of Cᵀ C (the second moment
    // of the feature-major clips, whose rows are the nt samples)
    let mut gram = SecondMomentAccumulator::<f32>::new(client, nt);
    gram.add(&points.handle, n, 0..n);
    let eig = symmetric_eigen::<f32>(client, &gram.into_sum(), nt, EigenOptions::default());
    let mut wpca = vec![0.0f32; opts.n_pcs * nt];
    for p in 0..opts.n_pcs {
        for t in 0..nt {
            wpca[p * nt + t] = eig.vectors[t * nt + p] as f32;
        }
    }
    progress(1, total);

    // EMUsort: drop HDBSCAN outliers before clustering
    let kept = match outliers {
        Some(mcs) => {
            let labels = execute_hdbscan_with_progress(client, &points, &HdbscanOptions::new(mcs), &mut |done, _| {
                progress(1 + done, total)
            });
            let inliers: Vec<u32> = (0..n as u32).filter(|&i| labels[i as usize] >= 0).collect();
            if inliers.len() >= opts.n_templates {
                points.gather(client, &inliers)
            } else {
                tracing::warn!(
                    n_inliers = inliers.len(),
                    n_clips = n,
                    n_templates = opts.n_templates,
                    "HDBSCAN kept too few clips for the universal templates; clustering all clips, outliers included"
                );
                points
            }
        }
        None => points,
    };

    // wTEMP: k-means centres, rows L2-normalized
    let offset = 1 + hdbscan_steps;
    let mut wtemp = match opts.clustering {
        TemplateClustering::KMeans => {
            let options = KMeansOptions { n_init: KMEANS_N_INIT, seed: opts.seed, ..Default::default() };
            execute_kmeans_with_progress(client, &kept, opts.n_templates, &options, &mut |done, _| {
                progress(offset + done, total)
            })
            .centers
        }
        TemplateClustering::EMeans => {
            let options = EMeansOptions { init: EMeansInit::PlusPlus, seed: opts.seed, ..Default::default() };
            // Its epochs fill the steps the k-means restarts would
            let steps = KMEANS_N_INIT as u64;
            execute_emeans_with_progress(client, &kept, opts.n_templates, &options, &mut |done, of| {
                progress(offset + done * steps / of.max(1), total)
            })
            .kmeans
            .centers
        }
    };
    for row in wtemp.chunks_exact_mut(nt) {
        let norm = row.iter().map(|v| v * v).sum::<f32>().sqrt();
        if norm > 0.0 {
            row.iter_mut().for_each(|v| *v /= norm);
        }
    }
    Ok(UniversalTemplates { nt, n_pcs: opts.n_pcs, n_templates: opts.n_templates, wpca, wtemp })
}

/// `clips` (`[n, nt]`) scaled as `scaling` says (energies in `f64`, scaled values in `f32`).
fn scale_clips(clips: &[f32], nt: usize, scaling: ClipScaling) -> Vec<f32> {
    let energies: Vec<f64> = clips.chunks_exact(nt).map(|c| c.iter().map(|&v| (v as f64).powi(2)).sum()).collect();
    match scaling {
        ClipScaling::PerClip => clips
            .chunks_exact(nt)
            .zip(&energies)
            .flat_map(|(clip, &e)| {
                let scale = if e > 0.0 { (1.0 / e.sqrt()) as f32 } else { 1.0 };
                clip.iter().map(move |&v| v * scale)
            })
            .collect(),
        ClipScaling::Common => {
            let n = energies.len().max(1) as f64;
            let mean = energies.iter().sum::<f64>() / n;
            let std = (energies.iter().map(|e| (e - mean).powi(2)).sum::<f64>() / n).sqrt();
            let scale = if std > 0.0 { (1.0 / std.sqrt()) as f32 } else { 1.0 };
            clips.iter().map(|&v| v * scale).collect()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Kilosort4 scales every clip to unit norm; EMUsort scales all by one factor (their ratios kept).
    #[test]
    fn clip_scaling_follows_each_sorter() {
        let nt = 4;
        let clips = [3.0f32, 0.0, 4.0, 0.0, /* norm 5 */ 0.0, 6.0, 0.0, 8.0 /* norm 10 */];
        let per = scale_clips(&clips, nt, ClipScaling::PerClip);
        for clip in per.chunks_exact(nt) {
            assert!((clip.iter().map(|v| v * v).sum::<f32>() - 1.0).abs() < 1e-6, "{clip:?}");
        }
        let common = scale_clips(&clips, nt, ClipScaling::Common);
        // Energies 25 and 100: std 37.5, factor 1 / sqrt(37.5); the second clip stays twice the first
        let factor = 1.0 / 37.5f32.sqrt();
        assert!(common.iter().zip(&clips).all(|(s, c)| (s - c * factor).abs() < 1e-6), "{common:?}");
    }

    #[test]
    fn isolated_peaks_become_clips() {
        // 3 channels, one isolated trough on channel 1 and two close ones on channel 0
        let (channels, samples, nt) = (3usize, 400usize, 21usize);
        let mut x = vec![0.0f32; channels * samples];
        x[samples + 200] = -12.0;
        // 6 samples apart: both are local maxima (±5 samples), neither is isolated (±nt/2)
        x[100] = -10.0;
        x[106] = -11.0;
        let mut clips = Vec::new();
        let n = extract_clips(&x, channels, samples, &ClipOptions { nt, nt0min: 7, thresholds: vec![6.0] }, &mut clips);
        assert_eq!(n, 1, "only the isolated peak");
        assert_eq!(clips[7], -12.0, "peak at nt0min");
        // A second threshold adds nothing new for the same peak
        let mut again = Vec::new();
        assert_eq!(
            extract_clips(
                &x,
                channels,
                samples,
                &ClipOptions { nt, nt0min: 7, thresholds: vec![6.0, 9.0] },
                &mut again
            ),
            1
        );
    }
}
