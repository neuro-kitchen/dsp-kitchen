//! The Curation views' charts, computed from a sorting (and, for waveforms and features, from
//! windows of its recording) for the units selected: what the app's Curation draws. The same
//! functions run in the app (desktop, a browser page) and on a server for a page it serves, so a
//! view looks the same wherever it was made. Two passes: [`from_spikes`] needs only the spike
//! trains (fast: shown at once), [`from_signal`] reads snippets (waveforms, features).

use serde::{Deserialize, Serialize};

use kitchen_plot::charts::XyGroup;

use super::charts::{Bars, Chart, ChartGrid, Ink, Layer, Lines, Marker, Points, Rows, unit_ink};
use dspk_synapse::curation::UnitPoint;
use dspk_synapse::curation::sorting::{SortingData, autocorrelogram, compute_isi_histogram, crosscorrelogram};
use dspk_synapse::curation::waveforms::{Snippets, Windows};

/// A view of Curation (how the app shows it, title and icon, is the app's).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ViewKind {
    Table,
    Waveforms,
    Features,
    Acg,
    Isi,
    Amplitude,
    Template,
    Similarity,
    Correlograms,
    Templates,
    Probe,
    /// Phy's feature view: PCs on the lead unit's best channels, pairwise.
    FeatureGrid,
    /// Phy's template-feature view: spikes projected on two units' templates.
    TemplateFeatures,
    /// Spikes per second over the recording.
    FiringRate,
    /// The lead unit's spike amplitudes as a histogram (cut off by the threshold?).
    AmplitudeHist,
    /// Every unit by amplitude and depth (Phy's cluster scatter).
    UnitScatter,
}

impl ViewKind {
    pub const ALL: [ViewKind; 16] = [
        Self::Table,
        Self::Waveforms,
        Self::Features,
        Self::FeatureGrid,
        Self::TemplateFeatures,
        Self::Acg,
        Self::Isi,
        Self::Amplitude,
        Self::AmplitudeHist,
        Self::FiringRate,
        Self::Template,
        Self::Similarity,
        Self::Correlograms,
        Self::Templates,
        Self::UnitScatter,
        Self::Probe,
    ];
}

/// The views [`from_signal`] makes (they read the recording).
pub const SIGNAL_VIEWS: [ViewKind; 4] =
    [ViewKind::Waveforms, ViewKind::Features, ViewKind::FeatureGrid, ViewKind::TemplateFeatures];

/// Waveforms and features: spikes per unit.
pub const SPIKES_PER_UNIT: usize = 300;
/// Correlograms: units shown at most (a grid of their pairs).
pub const CCG_MAX_UNITS: usize = 4;
/// Autocorrelogram and correlograms: ± window and bin (ms).
pub const ACG_HALF_MS: f64 = 50.0;
pub const ACG_BIN_MS: f64 = 1.0;
/// ISI: range and bin (ms).
pub const ISI_MAX_MS: f64 = 50.0;
pub const ISI_BIN_MS: f64 = 0.5;
/// The refractory period marked on the ISI (ms).
pub const REFRACTORY_MS: f64 = 1.5;
/// Amplitude over time: spikes drawn per unit at most.
pub const AMPLITUDE_POINTS: usize = 5000;
/// Firing rate: bin length (s).
pub const RATE_BIN_S: f64 = 10.0;
/// Amplitude histogram: bins.
pub const AMPLITUDE_BINS: usize = 60;
/// Feature grid: the lead unit's best channels shown (its extent's first, largest first).
pub const FEATURE_GRID_CHANNELS: usize = 3;

/// What the plots show (each view's ⋯ menu sets them).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PlotSettings {
    /// Correlograms: ± window and bin (ms).
    pub ccg_half_ms: f64,
    pub ccg_bin_ms: f64,
    /// ISI: range and bin (ms).
    pub isi_max_ms: f64,
    pub isi_bin_ms: f64,
    /// Waveforms and features: spikes per unit.
    pub spikes: usize,
}

impl Default for PlotSettings {
    fn default() -> Self {
        Self {
            ccg_half_ms: ACG_HALF_MS,
            ccg_bin_ms: ACG_BIN_MS,
            isi_max_ms: ISI_MAX_MS,
            isi_bin_ms: ISI_BIN_MS,
            spikes: SPIKES_PER_UNIT,
        }
    }
}

/// What to compute: for `units` (unit indices; the first leads), the views `wanted`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ViewsRequest {
    pub units: Vec<usize>,
    pub wanted: Vec<ViewKind>,
    pub settings: PlotSettings,
    /// The recording's length (s).
    pub duration_s: f32,
    /// The lead unit's channel in the signal read (the view's numbering: a view of a channel
    /// subset numbers its channels from 0).
    pub channel: usize,
    /// The feature grid's channels, in the signal's numbering (the lead unit's best).
    pub grid_channels: Vec<usize>,
}

/// The charts made, by view, and the unit scatter's points (amplitude, depth, unit) for picking.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Views {
    pub charts: Vec<(ViewKind, ChartGrid)>,
    pub scatter: Vec<(f32, f32, usize)>,
    /// The basis the features view was drawn with: a lasso on it selects by the same projection.
    #[serde(default)]
    pub features: Option<FeatureBasis>,
}

/// How the features view projects a spike: its channel (the signal's numbering), the snippet's
/// samples around the spike, and the PCA basis.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct FeatureBasis {
    pub channel: usize,
    pub before: u64,
    pub after: u64,
    pub basis: dspk_synapse::curation::waveforms::PcaBasis,
}

/// The ink of a snippet row's unit (`None`: unsorted).
fn ink_of(u: Option<u32>) -> Ink {
    u.map_or(Ink::Unsorted, |u| unit_ink(u as usize))
}

/// A chart without a title or categories, its `y` range as given.
fn chart(
    layers: Vec<Layer>,
    x_label: impl Into<String>,
    y_label: impl Into<String>,
    x: (f32, f32),
    y: (f32, f32),
) -> Chart {
    Chart {
        layers,
        x_label: x_label.into(),
        y_label: y_label.into(),
        x,
        y,
        y_fit: false,
        title: String::new(),
        x_categories: Vec::new(),
    }
}

/// A chart of counts: `y` from 0, fitted to what is shown.
fn counts_chart(layers: Vec<Layer>, x_label: &str, y_label: &str, x: (f32, f32)) -> Chart {
    Chart { y_fit: true, ..chart(layers, x_label, y_label, x, (0.0, 1.0)) }
}

fn bars(counts: &[u32], ink: Ink, start: f32, width: f32) -> Layer {
    Layer::Bars(Bars { ink, start, width, counts: counts.iter().map(|&c| c as f32).collect() })
}

fn points(ink: Ink, alpha: f32, radius: f32, points: Vec<(f32, f32)>) -> Layer {
    Layer::Points(Points { ink, alpha, radius, points, rows: Rows::none() })
}

/// The smallest and largest of `values` (`(∞, −∞)` for none).
fn min_max(values: impl IntoIterator<Item = f32>) -> (f32, f32) {
    values.into_iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), v| (lo.min(v), hi.max(v)))
}

/// The views of `request` that need only the spike trains: autocorrelogram, ISI, template,
/// correlograms, amplitude over time, probe, firing rate, amplitude histogram, unit scatter.
/// `stale` is asked between views: a newer request makes this one stop.
pub fn from_spikes(sorting: &SortingData, request: &ViewsRequest, stale: impl Fn() -> bool) -> Views {
    let mut out = Views::default();
    let Some(&lead) = request.units.first() else { return out };
    if stale() || lead >= sorting.units.len() {
        return out;
    }
    let (units, wanted, set, duration) = (&request.units, &request.wanted, &request.settings, request.duration_s);
    let mut put = |kind, grid: Option<ChartGrid>| out.charts.extend(grid.map(|g| (kind, g)));
    let times = sorting.unit_times(lead);
    put(ViewKind::Acg, Some(acg_view(sorting, lead, &times, set)));
    put(ViewKind::Isi, Some(isi_view(sorting, lead, &times, set)));
    put(ViewKind::Template, template_view(sorting, lead));
    if wanted.contains(&ViewKind::Correlograms) {
        put(ViewKind::Correlograms, Some(correlograms_view(sorting, units, set)));
    }
    if stale() {
        return out;
    }
    put(ViewKind::Amplitude, amplitude_view(sorting, units, duration));
    if wanted.contains(&ViewKind::Probe) {
        put(ViewKind::Probe, probe_view(sorting, units));
    }
    if wanted.contains(&ViewKind::FiringRate) {
        put(ViewKind::FiringRate, Some(firing_rate_view(sorting, units, duration)));
    }
    if wanted.contains(&ViewKind::AmplitudeHist) {
        put(ViewKind::AmplitudeHist, amplitude_hist_view(sorting, lead));
    }
    if wanted.contains(&ViewKind::UnitScatter) {
        let unit_points = sorting.unit_points(duration as f64);
        put(ViewKind::UnitScatter, unit_scatter_view(&unit_points, units));
        out.scatter = unit_points.iter().map(|p| (p.amplitude, p.depth, p.unit)).collect();
    }
    out
}

/// The bars of a correlogram (`counts` over ± the window) and zero lag marked, and its `x` range.
fn correlogram_layers(counts: &[u32], ink: Ink, set: &PlotSettings) -> (Vec<Layer>, (f32, f32)) {
    let (half, bin) = (set.ccg_half_ms as f32, set.ccg_bin_ms as f32);
    let x = (-half - bin / 2.0, half + bin / 2.0);
    (vec![bars(counts, ink, x.0, bin), Layer::Marker(Marker { x: 0.0 })], x)
}

fn acg_view(sorting: &SortingData, lead: usize, times: &[u64], set: &PlotSettings) -> ChartGrid {
    let counts = autocorrelogram(times, sorting.sample_rate, set.ccg_half_ms, set.ccg_bin_ms);
    let (layers, x) = correlogram_layers(&counts, unit_ink(lead), set);
    ChartGrid::one(counts_chart(layers, "lag (ms)", "spike pairs", x))
}

fn isi_view(sorting: &SortingData, lead: usize, times: &[u64], set: &PlotSettings) -> ChartGrid {
    let counts = compute_isi_histogram(times, sorting.sample_rate, set.isi_max_ms, set.isi_bin_ms);
    let layers = vec![
        bars(&counts, unit_ink(lead), 0.0, set.isi_bin_ms as f32),
        Layer::Marker(Marker { x: REFRACTORY_MS as f32 }),
    ];
    ChartGrid::one(counts_chart(layers, "interval (ms)", "intervals", (0.0, set.isi_max_ms as f32)))
}

/// The lead unit's template, one cell per channel of its extent.
fn template_view(sorting: &SortingData, lead: usize) -> Option<ChartGrid> {
    let template = &sorting.units[lead].template;
    let (before, rate) = (sorting.units[lead].extent.before as f32, sorting.sample_rate as f32);
    let amp = template.iter().flatten().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-6) * 1.1;
    let cells: Vec<Chart> = template
        .iter()
        .zip(&sorting.units[lead].extent.channels)
        .map(|(row, ch)| {
            let line = row.iter().enumerate().map(|(i, &v)| ((i as f32 - before) / rate * 1e3, v)).collect();
            let layers = vec![Layer::Lines(Lines { ink: unit_ink(lead), alpha: 1.0, width: 1.6, lines: vec![line] })];
            let x = (-before / rate * 1e3, (row.len() as f32 - before) / rate * 1e3);
            Chart { title: format!("ch {ch}"), ..chart(layers, "time (ms)", "template", x, (-amp, amp)) }
        })
        .collect();
    let cols = (cells.len() as f32).sqrt().ceil() as usize;
    (!cells.is_empty()).then_some(ChartGrid { cells, cols })
}

/// The first units' correlograms, every pair in a grid ([`CCG_MAX_UNITS`]).
fn correlograms_view(sorting: &SortingData, units: &[usize], set: &PlotSettings) -> ChartGrid {
    let shown: Vec<usize> = units.iter().copied().take(CCG_MAX_UNITS).collect();
    let ids: Vec<usize> = shown.iter().map(|&u| sorting.units[u].info.unit_id).collect();
    let trains: Vec<Vec<u64>> = shown.iter().map(|&u| sorting.unit_times(u)).collect();
    let mut cells = Vec::new();
    for (i, a) in trains.iter().enumerate() {
        for (j, b) in trains.iter().enumerate() {
            // A unit with itself is its autocorrelogram: a cross-correlogram of a train with
            // itself counts every spike against itself at zero lag (a bar the size of the unit)
            let counts = if i == j {
                autocorrelogram(a, sorting.sample_rate, set.ccg_half_ms, set.ccg_bin_ms)
            } else {
                crosscorrelogram(a, b, sorting.sample_rate, set.ccg_half_ms, set.ccg_bin_ms)
            };
            let ink = if i == j { unit_ink(shown[i]) } else { Ink::Unsorted };
            let (layers, x) = correlogram_layers(&counts, ink, set);
            cells.push(Chart { title: format!("{} × {}", ids[i], ids[j]), ..counts_chart(layers, "lag (ms)", "", x) });
        }
    }
    ChartGrid { cols: shown.len().max(1), cells }
}

/// Every unit's amplitudes over the recording; `None` without amplitudes.
fn amplitude_view(sorting: &SortingData, units: &[usize], duration: f32) -> Option<ChartGrid> {
    let of_units: Vec<Vec<(f32, f32)>> = units.iter().map(|&u| sorting.unit_amplitudes(u, AMPLITUDE_POINTS)).collect();
    let (lo, hi) = min_max(of_units.iter().flatten().map(|p| p.1));
    if !lo.is_finite() {
        return None;
    }
    let layers = units.iter().zip(of_units).map(|(&u, pts)| points(unit_ink(u), 0.5, 1.2, pts)).collect();
    let pad = (hi - lo).max(1e-6) * 0.05;
    let y = (lo.min(0.0) - pad, hi + pad);
    Some(ChartGrid::one(chart(layers, "time (s)", "amplitude", (0.0, duration), y)))
}

/// The probe's channels and every unit where it is, the selected ones larger.
fn probe_view(sorting: &SortingData, units: &[usize]) -> Option<ChartGrid> {
    let channels: Vec<(f32, f32)> = sorting.positions.iter().flatten().copied().collect();
    if channels.is_empty() {
        return None;
    }
    let (x0, x1) = min_max(channels.iter().map(|p| p.0));
    let (y0, y1) = min_max(channels.iter().map(|p| p.1));
    let mut layers = vec![points(Ink::Grid, 1.0, 1.5, channels)];
    for u in sorting.alive() {
        if let Some(p) = sorting.unit_position(u) {
            let (alpha, radius) = if units.contains(&u) { (1.0, 6.0) } else { (0.55, 3.0) };
            layers.push(points(unit_ink(u), alpha, radius, vec![p]));
        }
    }
    let pad = ((x1 - x0).max(y1 - y0) * 0.04).max(10.0);
    Some(ChartGrid::one(chart(layers, "x (µm)", "depth (µm)", (x0 - pad, x1 + pad), (y0 - pad, y1 + pad))))
}

/// Each selected unit's rate over the recording.
fn firing_rate_view(sorting: &SortingData, units: &[usize], duration: f32) -> ChartGrid {
    let mut hi = 0.0f32;
    let layers: Vec<Layer> = units
        .iter()
        .map(|&u| {
            let rate = sorting.firing_rate(u, duration as f64, RATE_BIN_S);
            hi = rate.iter().fold(hi, |m, &v| m.max(v));
            let line = rate.iter().enumerate().map(|(i, &v)| (((i as f64 + 0.5) * RATE_BIN_S) as f32, v)).collect();
            Layer::Lines(Lines { ink: unit_ink(u), alpha: 1.0, width: 1.6, lines: vec![line] })
        })
        .collect();
    ChartGrid::one(chart(layers, "time (s)", "spikes / s", (0.0, duration), (0.0, hi.max(1.0) * 1.1)))
}

/// The lead unit's amplitudes: a cut-off left edge means spikes lost under the threshold.
fn amplitude_hist_view(sorting: &SortingData, lead: usize) -> Option<ChartGrid> {
    let (lo, width, counts) = sorting.amplitude_histogram(lead, AMPLITUDE_BINS)?;
    let layers = vec![bars(&counts, unit_ink(lead), lo, width)];
    Some(ChartGrid::one(counts_chart(layers, "amplitude", "spikes", (lo, lo + width * counts.len() as f32))))
}

/// Every unit by amplitude and depth, sized by its spikes; the selected ones larger.
fn unit_scatter_view(unit_points: &[UnitPoint], units: &[usize]) -> Option<ChartGrid> {
    if unit_points.is_empty() {
        return None;
    }
    let layers = unit_points
        .iter()
        .map(|p| {
            let on = units.contains(&p.unit);
            let radius = (1.5 + (p.spikes as f32).sqrt() / 12.0).min(7.0) + if on { 2.0 } else { 0.0 };
            points(unit_ink(p.unit), if on { 1.0 } else { 0.6 }, radius, vec![(p.amplitude, p.depth)])
        })
        .collect();
    let (a0, a1) = min_max(unit_points.iter().map(|p| p.amplitude));
    let (d0, d1) = min_max(unit_points.iter().map(|p| p.depth));
    let (pa, pd) = (((a1 - a0) * 0.06).max(1e-3), ((d1 - d0) * 0.06).max(10.0));
    Some(ChartGrid::one(chart(layers, "amplitude", "depth (µm)", (a0 - pa, a1 + pa), (d0 - pd, d1 + pd))))
}

/// The views of `request` read from the recording ([`SIGNAL_VIEWS`]): waveforms, features (PC1 ·
/// PC2), the feature grid and the template features, from snippets cut out of `windows`.
pub fn from_signal(
    sorting: &SortingData,
    windows: &Windows,
    request: &ViewsRequest,
    stale: impl Fn() -> bool,
) -> Views {
    let mut out = Views::default();
    let (units, wanted) = (&request.units, &request.wanted);
    if stale() || units.is_empty() || !SIGNAL_VIEWS.iter().any(|k| wanted.contains(k)) {
        return out;
    }
    let groups = SnippetGroups::new(Snippets::read(sorting, windows, units, request.channel, request.settings.spikes));
    let snippets = &groups.snippets;
    let mut put = |kind, grid: Option<ChartGrid>| out.charts.extend(grid.map(|g| (kind, g)));
    let unit_label = windows.units.get(request.channel).cloned().unwrap_or_default();
    put(ViewKind::Waveforms, waveforms_view(&groups, sorting.sample_rate as f32, unit_label));
    // The host basis, kept: what is drawn is what a lasso on it selects
    let basis = snippets.pca_basis();
    if let Some(basis) = &basis {
        let pcs: Vec<(f32, f32)> =
            snippets.rows.iter().map(|(_, _, r)| basis.project(r)).map(|p| (p[0], p[1])).collect();
        put(ViewKind::Features, groups.scatter(&pcs, 1.6, "PC1", "PC2").map(ChartGrid::one));
    }
    if wanted.contains(&ViewKind::FeatureGrid) && !stale() {
        put(ViewKind::FeatureGrid, feature_grid_view(sorting, windows, request, &groups));
    }
    if wanted.contains(&ViewKind::TemplateFeatures) && units.len() >= 2 {
        put(ViewKind::TemplateFeatures, template_features_view(sorting, units[0], units[1], &groups));
    }
    out.features = basis.map(|basis| FeatureBasis {
        channel: request.channel,
        before: snippets.before,
        after: snippets.after,
        basis,
    });
    out
}

/// Snippets and the units they are of (`None`: unsorted), in order.
struct SnippetGroups {
    snippets: Snippets,
    groups: Vec<Option<u32>>,
}

impl SnippetGroups {
    fn new(snippets: Snippets) -> Self {
        let mut groups: Vec<Option<u32>> = snippets.rows.iter().map(|(u, _, _)| *u).collect();
        groups.sort();
        groups.dedup();
        Self { snippets, groups }
    }

    fn rows_of(&self, group: Option<u32>) -> Vec<&Vec<f32>> {
        self.snippets.rows.iter().filter(|(u, _, _)| *u == group).map(|(_, _, r)| r).collect()
    }

    /// One point per snippet, coloured by unit.
    fn scatter(&self, points: &[(f32, f32)], radius: f32, x: &str, y: &str) -> Option<Chart> {
        let groups = self
            .groups
            .iter()
            .map(|g| {
                let of_unit = self.snippets.rows.iter().zip(points).filter(|((u, _, _), _)| u == g);
                XyGroup::new(ink_of(*g), of_unit.map(|(_, p)| *p).collect())
            })
            .collect();
        kitchen_plot::charts::xy::scatter(groups, radius, x, y).map(|c| c.titled(String::new()))
    }
}

/// Every unit's snippets, and its mean over them.
fn waveforms_view(groups: &SnippetGroups, rate: f32, y_label: String) -> Option<ChartGrid> {
    let snippets = &groups.snippets;
    let before = snippets.before as f32;
    let ms = |i: usize| (i as f32 - before) / rate * 1e3;
    let (lo, hi) = min_max(snippets.rows.iter().flat_map(|(_, _, r)| r.iter().copied()).filter(|v| v.is_finite()));
    if !lo.is_finite() {
        return None;
    }
    let line = |r: &Vec<f32>| -> Vec<(f32, f32)> { r.iter().enumerate().map(|(i, &v)| (ms(i), v)).collect() };
    let mut layers: Vec<Layer> = groups
        .groups
        .iter()
        .map(|&g| {
            let lines = groups.rows_of(g).into_iter().map(line).collect();
            Layer::Lines(Lines { ink: ink_of(g), alpha: 0.12, width: 1.0, lines })
        })
        .collect();
    for &g in groups.groups.iter().filter(|g| g.is_some()) {
        let rows = groups.rows_of(g);
        if let Some(n) = rows.first().map(|r| r.len()) {
            let mean: Vec<(f32, f32)> =
                (0..n).map(|i| (ms(i), rows.iter().map(|r| r[i]).sum::<f32>() / rows.len() as f32)).collect();
            layers.push(Layer::Lines(Lines { ink: ink_of(g), alpha: 1.0, width: 2.2, lines: vec![mean] }));
        }
    }
    let n = (snippets.before + snippets.after) as usize;
    let pad = (hi - lo).max(1e-6) * 0.05;
    let x = (ms(0), ms(n.saturating_sub(1)));
    Some(ChartGrid::one(chart(layers, "time (ms)", y_label, x, (lo - pad, hi + pad))))
}

/// Phy's feature view: on each best channel PC1 × PC2, between two channels their PC1s (the same
/// spikes are cut on every channel, in the same order).
fn feature_grid_view(
    sorting: &SortingData,
    windows: &Windows,
    request: &ViewsRequest,
    groups: &SnippetGroups,
) -> Option<ChartGrid> {
    let channels = &request.grid_channels;
    let reads: Vec<Snippets> = channels
        .iter()
        .map(|&c| Snippets::read(sorting, windows, &request.units, c, request.settings.spikes))
        .collect();
    let n = groups.snippets.rows.len();
    if n < 3 || reads.iter().any(|r| r.rows.len() != n) {
        return None;
    }
    let pcs: Vec<Vec<[f32; 2]>> = reads.iter().map(Snippets::pca2).collect();
    let k = reads.len();
    let mut cells = Vec::new();
    for i in 0..k {
        for j in 0..k {
            let points: Vec<(f32, f32)> = (0..n)
                .map(|r| if i == j { (pcs[i][r][0], pcs[i][r][1]) } else { (pcs[j][r][0], pcs[i][r][0]) })
                .collect();
            let (ci, cj) = (channels[i], channels[j]);
            let (x, y, title) = if i == j {
                ("PC1".to_string(), "PC2".to_string(), format!("ch {ci}"))
            } else {
                (format!("PC1 ch {cj}"), format!("PC1 ch {ci}"), format!("ch {cj} × ch {ci}"))
            };
            cells.extend(groups.scatter(&points, 1.4, &x, &y).map(|c| c.titled(title)));
        }
    }
    (cells.len() == k * k).then_some(ChartGrid { cells, cols: k })
}

/// Phy's template-feature view: the spikes of units `a` and `b` on both templates.
fn template_features_view(sorting: &SortingData, a: usize, b: usize, groups: &SnippetGroups) -> Option<ChartGrid> {
    let channel = sorting.units[a].info.primary_channel;
    let (ta, tb) = (sorting.template_on(a, channel)?, sorting.template_on(b, channel)?);
    let points: Vec<(f32, f32)> = groups.snippets.template_features(ta, tb).into_iter().map(|p| (p[0], p[1])).collect();
    let on = |u: usize| format!("on unit {}'s template", sorting.units[u].info.unit_id);
    groups.scatter(&points, 1.4, &on(a), &on(b)).map(ChartGrid::one)
}

#[cfg(test)]
mod tests {
    use super::*;
    use dspk_synapse::curation::sorting::testing::sorting_of_units;

    /// From the spike trains: the views asked for, coloured by unit, and nothing for no units.
    #[test]
    fn the_spike_views_are_made_for_the_units_asked() {
        let mut s = sorting_of_units(&[(5, 0, 6), (6, 1, 4)]);
        s.amplitudes = vec![1.0; 10];
        s.positions = vec![Some((0.0, 20.0)), Some((16.0, 40.0))];
        let request = ViewsRequest {
            units: vec![0, 1],
            wanted: vec![ViewKind::Correlograms, ViewKind::FiringRate, ViewKind::UnitScatter, ViewKind::Probe],
            settings: PlotSettings::default(),
            duration_s: 0.1,
            channel: 0,
            grid_channels: vec![0],
        };
        let views = from_spikes(&s, &request, || false);
        let kinds: Vec<ViewKind> = views.charts.iter().map(|(k, _)| *k).collect();
        for k in [
            ViewKind::Acg,
            ViewKind::Isi,
            ViewKind::Template,
            ViewKind::Correlograms,
            ViewKind::Amplitude,
            ViewKind::FiringRate,
            ViewKind::UnitScatter,
            ViewKind::Probe,
        ] {
            assert!(kinds.contains(&k), "{k:?} in {kinds:?}");
        }
        let ccg = &views.charts.iter().find(|(k, _)| *k == ViewKind::Correlograms).unwrap().1;
        assert_eq!((ccg.cols, ccg.cells.len()), (2, 4), "two units: a 2 × 2 grid");
        assert!(matches!(&ccg.cells[0].layers[0], Layer::Bars(b) if b.ink == unit_ink(0)));
        // A unit with itself is its autocorrelogram: no count at zero lag (a spike is not its own
        // neighbour), on both diagonal cells
        for cell in [&ccg.cells[0], &ccg.cells[3]] {
            let Layer::Bars(Bars { counts, .. }) = &cell.layers[0] else { panic!("bars") };
            assert_eq!(counts[counts.len() / 2], 0.0, "{}: zero lag", cell.title);
        }
        assert_eq!(views.scatter.len(), 2);
        // Asked for no views of the optional kinds: only those always made
        let few = from_spikes(&s, &ViewsRequest { wanted: vec![], ..request.clone() }, || false);
        assert!(!few.charts.iter().any(|(k, _)| *k == ViewKind::Correlograms));
        // No units: nothing; stale at once: nothing
        assert!(from_spikes(&s, &ViewsRequest { units: vec![], ..request.clone() }, || false).charts.is_empty());
        assert!(from_spikes(&s, &request, || true).charts.is_empty());
    }
}
