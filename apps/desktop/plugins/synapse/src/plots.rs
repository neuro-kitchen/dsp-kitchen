//! The Sorting workspace's plots, drawn on the CPU into frames (as the trace renderer does) on a
//! background thread: waveform overlays and the 2-D feature space.

use dspk_app_api::ui::plot::canvas::{Frame, Pixel};
use dspk_app_api::ui::theme::palette::Palette;

use crate::sorting::Snippets;

/// A frame as an image GPUI shows (kitchen-plot's).
pub use kitchen_plot::gpui::to_image;
/// A line through `points` (pixels), anti-aliased, in either direction (kitchen-plot's).
pub use kitchen_plot::raster::marks::line::polyline;

/// Opacity of one spike's waveform (many overlap).
const WAVE_ALPHA: f32 = 0.12;
/// Opacity of a point of the feature space.
const POINT_ALPHA: f32 = 0.5;

fn colour(unit: Option<u32>, palette: &Palette) -> Pixel {
    unit.map_or(palette.unsorted(), |u| palette.instance(u as u64))
}

/// How a plot is drawn: its colours, its size in pixels, and how much larger than on a plain
/// screen its lines are.
#[derive(Clone, Copy)]
pub struct PlotStyle<'a> {
    pub palette: &'a Palette,
    pub width: u32,
    pub height: u32,
    pub scale: f32,
}

impl PlotStyle<'_> {
    /// An empty plot: the palette's background.
    fn blank(&self) -> Frame {
        let mut frame = Frame::new(self.width, self.height);
        frame.canvas().pixels.fill(self.palette.background);
        frame
    }
}

/// Every snippet in its unit's colour (unsorted grey), then each unit's mean on top.
pub fn waveforms(snippets: &Snippets, style: &PlotStyle) -> Frame {
    let &PlotStyle { palette, width, height, scale } = style;
    let mut frame = style.blank();
    let mut canvas = frame.canvas();
    let n = (snippets.before + snippets.after) as usize;
    if snippets.rows.is_empty() || n < 2 {
        return frame;
    }
    // Amplitude range: 1st–99th percentile of every value, with a margin
    let mut all: Vec<f32> =
        snippets.rows.iter().flat_map(|(_, _, r)| r.iter().copied()).filter(|v| v.is_finite()).collect();
    all.sort_by(f32::total_cmp);
    let q = |p: f32| all[((all.len() - 1) as f32 * p) as usize];
    let (lo, hi) = (q(0.005), q(0.995));
    let span = (hi - lo).max(1e-6) * 1.1;
    let mid = 0.5 * (hi + lo);
    let (w, h) = (width as f32, height as f32);
    let to_px = |i: usize, v: f32| (i as f32 / (n - 1) as f32 * (w - 1.0), h * 0.5 - (v - mid) / span * h);
    // Spike time
    let x0 = to_px(snippets.before as usize, 0.0).0;
    canvas.vline(x0 as usize, 0, height as usize, palette.grid);
    let row_points = |r: &[f32]| r.iter().enumerate().map(|(i, &v)| to_px(i, v)).collect::<Vec<_>>();
    // Unsorted first (under), then units
    for (u, _, r) in
        snippets.rows.iter().filter(|(u, _, _)| u.is_none()).chain(snippets.rows.iter().filter(|(u, _, _)| u.is_some()))
    {
        polyline(&mut canvas, &row_points(r), colour(*u, palette), WAVE_ALPHA, scale);
    }
    let mut units: Vec<u32> = snippets.rows.iter().filter_map(|(u, _, _)| *u).collect();
    units.sort_unstable();
    units.dedup();
    for u in units {
        let rows: Vec<&Vec<f32>> = snippets.rows.iter().filter(|(x, _, _)| *x == Some(u)).map(|(_, _, r)| r).collect();
        let mean: Vec<f32> = (0..n).map(|i| rows.iter().map(|r| r[i]).sum::<f32>() / rows.len() as f32).collect();
        polyline(&mut canvas, &row_points(&mean), palette.text, 1.0, 3.0 * scale);
        polyline(&mut canvas, &row_points(&mean), colour(Some(u), palette), 1.0, 1.6 * scale);
    }
    frame
}

/// `points[k]` (PC1, PC2) of spike `units[k]`, coloured by unit, unsorted grey underneath.
pub fn scatter(points: &[[f32; 2]], units: &[Option<u32>], style: &PlotStyle) -> Frame {
    let &PlotStyle { palette, width, height, scale } = style;
    let mut frame = style.blank();
    let mut canvas = frame.canvas();
    if points.is_empty() {
        return frame;
    }
    let range = |i: usize| {
        let mut v: Vec<f32> = points.iter().map(|p| p[i]).filter(|v| v.is_finite()).collect();
        v.sort_by(f32::total_cmp);
        let (a, b) = (v[(v.len() - 1) / 200], v[(v.len() - 1) - (v.len() - 1) / 200]);
        let pad = (b - a).max(1e-6) * 0.08;
        (a - pad, b + pad)
    };
    let ((x0, x1), (y0, y1)) = (range(0), range(1));
    let (w, h) = (width as f32, height as f32);
    // Axes through zero
    let zx = (-x0 / (x1 - x0) * w).clamp(0.0, w - 1.0);
    let zy = (h - (-y0 / (y1 - y0)) * h).clamp(0.0, h - 1.0);
    canvas.vline(zx as usize, 0, height as usize, palette.grid);
    canvas.rect(0.0, zy, w, zy + 1.0, palette.grid, 1.0);
    let r = 1.6 * scale;
    let order =
        (0..points.len()).filter(|&k| units[k].is_none()).chain((0..points.len()).filter(|&k| units[k].is_some()));
    for k in order {
        let [a, b] = points[k];
        let (x, y) = ((a - x0) / (x1 - x0) * w, h - (b - y0) / (y1 - y0) * h);
        canvas.rect(x - r, y - r, x + r, y + r, colour(units[k], palette), POINT_ALPHA);
    }
    frame
}

/// A histogram: `counts` as bars in `c`; `marker` draws a vertical line at that bin (e.g. zero
/// lag, or the refractory period).
pub fn bars(counts: &[u32], c: Pixel, marker: Option<f32>, style: &PlotStyle) -> Frame {
    let &PlotStyle { palette, width, height, .. } = style;
    let mut frame = style.blank();
    let mut canvas = frame.canvas();
    let peak = counts.iter().copied().max().unwrap_or(0).max(1) as f32;
    let (w, h) = (width as f32, height as f32);
    let bw = w / counts.len().max(1) as f32;
    if let Some(m) = marker {
        canvas.vline((m * bw) as usize, 0, height as usize, palette.grid);
    }
    for (i, &n) in counts.iter().enumerate() {
        let top = h - (n as f32 / peak) * (h - 2.0);
        canvas.rect(i as f32 * bw + 0.5, top, (i + 1) as f32 * bw - 0.5, h, c, 0.9);
    }
    frame
}

/// A unit card (Plexon style): its waveform's mean ± one standard deviation over `rows` (top),
/// and its ISI histogram (bottom, the refractory bin marked).
pub fn unit_card(mean: &[f32], sd: &[f32], isi: &[u32], refractory_bin: f32, c: Pixel, style: &PlotStyle) -> Frame {
    let &PlotStyle { palette, width, height, scale } = style;
    let mut frame = style.blank();
    let mut canvas = frame.canvas();
    let (w, h) = (width as f32, height as f32);
    let wave_h = h * 0.62;
    let n = mean.len();
    if n >= 2 {
        let lo = mean.iter().zip(sd).map(|(m, s)| m - s).fold(f32::INFINITY, f32::min);
        let hi = mean.iter().zip(sd).map(|(m, s)| m + s).fold(f32::NEG_INFINITY, f32::max);
        let span = (hi - lo).max(1e-6) * 1.15;
        let mid = 0.5 * (hi + lo);
        let px_of =
            |i: usize, v: f32| (i as f32 / (n - 1) as f32 * (w - 1.0), wave_h * 0.5 - (v - mid) / span * wave_h);
        canvas.rect(0.0, wave_h * 0.5, w, wave_h * 0.5 + 1.0, palette.grid, 1.0);
        let band =
            |sign: f32| mean.iter().zip(sd).enumerate().map(|(i, (m, s))| px_of(i, m + sign * s)).collect::<Vec<_>>();
        polyline(&mut canvas, &band(1.0), c, 0.6, 1.0 * scale);
        polyline(&mut canvas, &band(-1.0), c, 0.6, 1.0 * scale);
        let m: Vec<(f32, f32)> = mean.iter().enumerate().map(|(i, &v)| px_of(i, v)).collect();
        polyline(&mut canvas, &m, c, 1.0, 2.0 * scale);
    }
    // ISI histogram under the waveform
    let (top, bottom) = (wave_h + 4.0, h - 1.0);
    canvas.rect(0.0, top - 2.0, w, top - 1.0, palette.grid, 1.0);
    let peak = isi.iter().copied().max().unwrap_or(0).max(1) as f32;
    let bw = w / isi.len().max(1) as f32;
    canvas.vline((refractory_bin * bw) as usize, top as usize, bottom as usize, palette.grid);
    for (i, &n) in isi.iter().enumerate() {
        let y = bottom - (n as f32 / peak) * (bottom - top);
        canvas.rect(i as f32 * bw + 0.3, y, (i + 1) as f32 * bw - 0.3, bottom, c, 0.9);
    }
    frame
}

/// One unit's template rows (largest channels first) in the cell at (`x0`, `y0`) of `frame`, on
/// one amplitude scale: the first row solid, the others fainter. `style`'s size is the cell's.
pub fn template_cell(frame: &mut Frame, (x0, y0): (u32, u32), rows: &[Vec<f32>], c: Pixel, style: &PlotStyle) {
    let &PlotStyle { palette, width, height, scale } = style;
    let mut canvas = frame.canvas();
    let (x0, y0, w, h) = (x0 as f32, y0 as f32, width as f32, height as f32);
    let pad = 6.0 * scale;
    let mid = y0 + h * 0.5;
    canvas.rect(x0 + pad, mid, x0 + w - pad, mid + 1.0, palette.grid, 0.6);
    let amp = rows.iter().flatten().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-6);
    for (k, row) in rows.iter().enumerate().rev() {
        let n = row.len().max(2);
        let pts: Vec<(f32, f32)> = row
            .iter()
            .enumerate()
            .map(|(i, &v)| (x0 + pad + i as f32 / (n - 1) as f32 * (w - 2.0 * pad), mid - v / amp * (h * 0.5 - pad)))
            .collect();
        let alpha = if k == 0 { 1.0 } else { 0.45 };
        polyline(&mut canvas, &pts, c, alpha, (if k == 0 { 1.6 } else { 1.0 }) * scale);
    }
}
