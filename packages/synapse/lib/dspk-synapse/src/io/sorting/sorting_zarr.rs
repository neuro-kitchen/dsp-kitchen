//! `.sorting.zarr` stores ↔ [`SortingOutput`]. The store itself is read and written by
//! [`neuro_io::zarr::sorting_zarr::SortingZarr`]; it keeps every unit metric, so nothing is
//! recomputed on load.

use std::path::Path;

use dspk_ops::base::{DspError, DspResult};
use neuro_io::npy::NpyArray;
use neuro_io::templates::TemplateAxisOrder;
use neuro_io::zarr::sorting_zarr::{SORTING_ZARR_FORMAT, SortingZarr, SortingZarrManifest, SortingZarrUnit};
use serde_json::Value;

use crate::types::{SortedUnit, SortingOutput, UnitQualityLabel, pack_templates, unpack_template};

/// A label as the store writes it (its serde name, e.g. `SingleUnit`).
fn label_text(label: UnitQualityLabel) -> String {
    match serde_json::to_value(label) {
        Ok(Value::String(s)) => s,
        _ => label.as_str().to_string(),
    }
}

/// A stored label: serde names and their aliases, else Phy names.
fn parse_label(text: &str) -> UnitQualityLabel {
    serde_json::from_value(Value::String(text.to_string())).unwrap_or_else(|_| UnitQualityLabel::parse(text))
}

/// The store form of a [`SortingOutput`] (templates `[units, channels, samples]` on the probe's
/// channels, unit row order).
pub fn from_sorting_output(so: &SortingOutput) -> SortingZarr {
    let units = so
        .units
        .iter()
        .map(|u| SortingZarrUnit {
            unit_id: u.unit_id,
            primary_channel: u.primary_channel,
            quality_label: label_text(u.quality_label),
            snr: u.snr,
            firing_rate_hz: u.firing_rate_hz,
            isi_violation_ratio: u.isi_violation_ratio,
            presence_ratio: u.presence_ratio,
            amplitude_cutoff: u.amplitude_cutoff,
            composite_score: u.composite_score,
            num_spikes: u.spike_samples.len(),
        })
        .collect();
    let manifest = SortingZarrManifest {
        dsp_format: SORTING_ZARR_FORMAT.into(),
        sorter_name: so.sorter_name.clone(),
        sample_rate_hz: so.sample_rate_hz,
        total_samples: so.total_samples,
        recording_meta: serde_json::to_value(&so.recording_meta).unwrap_or(Value::Null),
        probe: so.probe.clone(),
        drift: so.drift.as_ref().and_then(|d| serde_json::to_value(d).ok()),
        units,
    };

    let (spike_times, spike_clusters, amplitudes, locations) = so.flattened_spikes();
    let probe_channels = so.probe.as_ref().map_or(0, |p| p.total_channels());
    let packed = pack_templates(
        so.units.iter().enumerate().map(|(row, u)| (row, u.template.as_ref())),
        probe_channels,
        TemplateAxisOrder::ChannelsSamples,
    );
    let (templates_mean, templates_std, templates_se) = match packed {
        Some((shape, mean, sd, se)) => (Some(NpyArray { data: mean, shape: shape.to_vec() }), Some(sd), Some(se)),
        None => (None, None, None),
    };
    SortingZarr {
        manifest,
        spike_times,
        spike_clusters,
        amplitudes,
        locations,
        templates_mean,
        templates_std,
        templates_se,
    }
}

/// Whether the store's templates are one row per unit, in the units' order.
fn templates_by_row(store: &SortingZarr) -> bool {
    store.templates_mean.as_ref().is_none_or(|t| t.shape.first() == Some(&store.manifest.units.len()))
}

/// Refuses a store whose templates are not one row per unit (early dspk stores indexed them by
/// unit id): read by row they would belong to other units.
pub(crate) fn check_template_rows(store: &SortingZarr, path: &Path) -> DspResult<()> {
    if templates_by_row(store) {
        return Ok(());
    }
    let rows = store.templates_mean.as_ref().and_then(|t| t.shape.first().copied()).unwrap_or(0);
    Err(DspError::UnsupportedFormat(format!(
        "{}: {rows} template rows for {} units (a store of an early version, templates by unit id): sort the recording again",
        path.display(),
        store.manifest.units.len()
    )))
}

/// A store as a [`SortingOutput`] (stored metrics and labels kept as written). Templates that are
/// not one row per unit are left out ([`load_sorting_zarr`] refuses such a store).
pub fn to_sorting_output(store: &SortingZarr) -> SortingOutput {
    let m = &store.manifest;
    let templates = store.templates_mean.as_ref().filter(|_| templates_by_row(store));
    let mut groups = SortingOutput::group_spikes_by_cluster(
        &store.spike_times,
        &store.spike_clusters,
        &store.amplitudes,
        &store.locations,
    );
    let units = m
        .units
        .iter()
        .enumerate()
        .map(|(row, meta)| {
            let (spike_samples, amplitudes_uv, locations_um) = groups.remove(&meta.unit_id).unwrap_or_default();
            let template = templates.and_then(|t| {
                let shape: [usize; 3] = t.shape.as_slice().try_into().ok()?;
                unpack_template(
                    row,
                    shape,
                    TemplateAxisOrder::ChannelsSamples,
                    &t.data,
                    store.templates_std.as_deref(),
                    store.templates_se.as_deref(),
                    meta.num_spikes.max(spike_samples.len()),
                )
            });
            SortedUnit {
                unit_id: meta.unit_id,
                primary_channel: meta.primary_channel,
                spike_samples,
                amplitudes_uv,
                locations_um,
                template,
                quality_label: parse_label(&meta.quality_label),
                snr: meta.snr,
                firing_rate_hz: meta.firing_rate_hz,
                isi_violation_ratio: meta.isi_violation_ratio,
                presence_ratio: meta.presence_ratio,
                amplitude_cutoff: meta.amplitude_cutoff,
                composite_score: meta.composite_score,
            }
        })
        .collect();

    let drift = m.drift.clone().and_then(|d| serde_json::from_value(d).ok());
    SortingOutput::new(m.sorter_name.clone(), m.sample_rate_hz, m.total_samples, m.probe.clone(), units, drift)
        .with_recording_meta(serde_json::from_value(m.recording_meta.clone()).unwrap_or_default())
}

/// Saves a [`SortingOutput`] as a `.sorting.zarr` store.
///
/// # Errors
///
/// Fails ([`DspError::Io`](dspk_ops::base::DspError::Io)) when the path cannot be written.
pub fn save_sorting_zarr(sorting: &SortingOutput, dir: &Path) -> DspResult<()> {
    Ok(from_sorting_output(sorting).write(dir)?)
}

/// Loads a `.sorting.zarr` store as a [`SortingOutput`].
///
/// # Errors
///
/// Fails ([`DspError::Io`](dspk_ops::base::DspError::Io) and others) when the path cannot be read or is not in that format.
pub fn load_sorting_zarr(dir: &Path) -> DspResult<SortingOutput> {
    let store = SortingZarr::read(dir)?;
    check_template_rows(&store, dir)?;
    Ok(to_sorting_output(&store))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::probe::{Position3D, SensorLayout, SensorSite};
    use crate::types::WaveformTemplate;

    #[test]
    fn test_sorting_zarr_roundtrip() {
        let dir = std::env::temp_dir().join(format!("dsp_zarr_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);

        let times = vec![500u64, 1200, 2900];
        let amps = vec![95.0f32, 105.0, 100.0];
        let locs = vec![[0.0, 10.0, 20.0], [0.0, 10.0, 20.0], [0.0, 10.0, 20.0]];
        let t_mean = vec![0.0f32; 2 * 20];
        let template = WaveformTemplate::with_count(vec![0, 1], 20, 3, t_mean, vec![1.0; 40]);

        let unit0 = SortedUnit::from_spikes(5, 1, times, amps, locs, Some(template), 30_000.0, 5000, 10.0);
        let contacts = vec![
            SensorSite::new(0, Position3D::new(0.0, 0.0, 0.0), 0),
            SensorSite::new(1, Position3D::new(0.0, 20.0, 0.0), 0),
        ];
        let probe = SensorLayout::new("2ch", contacts);
        let orig = SortingOutput::new("zarr_test_sorter", 30_000.0, 5000, Some(probe), vec![unit0], None);

        save_sorting_zarr(&orig, &dir).unwrap();
        assert!(dir.join("zarr.json").exists());
        assert!(dir.join("spikes").join("times").join("zarr.json").exists());
        assert!(dir.join("templates").join("mean").join("zarr.json").exists());

        let loaded = load_sorting_zarr(&dir).unwrap();
        assert_eq!(loaded.sorter_name, "zarr_test_sorter");
        assert_eq!(loaded.units.len(), 1);
        assert_eq!(loaded.units[0].unit_id, 5);
        assert_eq!(loaded.units[0].primary_channel, 1);
        assert_eq!(loaded.units[0].quality_label, orig.units[0].quality_label);
        assert_eq!(loaded.units[0].spike_samples, orig.units[0].spike_samples);
        assert_eq!(loaded.units[0].locations_um, orig.units[0].locations_um);
        assert!(loaded.units[0].template.is_some());

        // Templates indexed by unit id (6 rows for the one unit 5): refused, not read by row
        let mut by_id = from_sorting_output(&orig);
        by_id.templates_mean = Some(NpyArray { data: vec![0.0; 6 * 2 * 20], shape: vec![6, 2, 20] });
        (by_id.templates_std, by_id.templates_se) = (None, None);
        assert!(to_sorting_output(&by_id).units[0].template.is_none());
        let err = check_template_rows(&by_id, &dir).unwrap_err();
        assert!(err.to_string().contains("6 template rows for 1 units"), "{err}");

        std::fs::remove_dir_all(&dir).unwrap();
    }
}
