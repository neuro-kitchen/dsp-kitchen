//! Row thumbnail provider for dsp-kitchen's curation units table: renders off the UI thread in
//! three styles:
//! - `template`: mean waveform on the peak channel
//! - `template_sem`: mean waveform with SEM error bars (as the sorting view draws it)
//! - `peak_channels`: stacked traces of the channels around the peak

use std::sync::Arc;

use kitchen_table::{ThumbnailPixels, ThumbnailProvider, ThumbnailRequest, ThumbnailStyle};

use crate::sorting::SortingData;

/// Renders per-unit template thumbnails for [`kitchen_table::TableView`].
pub struct UnitThumbnails {
    sorting: Arc<SortingData>,
    rows: Vec<usize>,
    colors: Vec<[u8; 3]>,
}

impl UnitThumbnails {
    pub fn new(sorting: Arc<SortingData>, rows: Vec<usize>, colors: Vec<[u8; 3]>) -> Self {
        Self { sorting, rows, colors }
    }
}

impl ThumbnailProvider for UnitThumbnails {
    fn styles(&self) -> Vec<ThumbnailStyle> {
        vec![
            ThumbnailStyle::new("template", "Template"),
            ThumbnailStyle::new("template_sem", "Template with SEM"),
            ThumbnailStyle::new("peak_channels", "Channels around peak"),
        ]
    }

    fn render(&self, req: &ThumbnailRequest) -> Option<ThumbnailPixels> {
        let &unit_idx = self.rows.get(req.row)?;
        let unit = self.sorting.units.get(unit_idx)?;
        if unit.template.is_empty() || unit.template[0].len() < 2 {
            return None;
        }
        let (w, h) = (req.width.max(16) as usize, req.height.max(12) as usize);
        let rgb = self.colors.get(req.row).copied().unwrap_or([90, 180, 255]);
        let mut rgba = vec![0u8; w * h * 4];

        match req.style.as_ref() {
            "peak_channels" => {
                let n_ch = unit.template.len().min(4);
                let max_abs =
                    unit.template[..n_ch].iter().flat_map(|t| t.iter()).fold(0.0f32, |m, &v| m.max(v.abs())).max(1e-6);
                let band_h = h as f32 / n_ch as f32;
                for (c, trace) in unit.template[..n_ch].iter().enumerate() {
                    let cy = (c as f32 + 0.5) * band_h;
                    let amp = (band_h * 0.42) / max_abs;
                    let alpha = if c == 0 { 255 } else { 170 };
                    draw_trace(&mut rgba, w, h, trace, cy, amp, [rgb[0], rgb[1], rgb[2], alpha]);
                }
            }
            "template_sem" => {
                let trace = &unit.template[0];
                let max_abs = trace.iter().fold(0.0f32, |m, &v| m.max(v.abs())).max(1e-6);
                // Estimate SEM from peak SNR and spike count (matches sorting view error-bar scale)
                let n_spikes = (unit.info.num_spikes.max(1) as f32).sqrt();
                let snr = unit.info.snr.max(0.5);
                let sem = (max_abs / snr / n_spikes).clamp(max_abs * 0.04, max_abs * 0.35);
                let scale = max_abs + sem;
                let cy = h as f32 * 0.5;
                let amp = (h as f32 * 0.42) / scale;
                draw_sem_bars(&mut rgba, w, h, trace, sem, cy, amp, [rgb[0], rgb[1], rgb[2], 105]);
                draw_trace(&mut rgba, w, h, trace, cy, amp, [rgb[0], rgb[1], rgb[2], 255]);
            }
            _ => {
                let trace = &unit.template[0];
                let max_abs = trace.iter().fold(0.0f32, |m, &v| m.max(v.abs())).max(1e-6);
                let cy = h as f32 * 0.5;
                let amp = (h as f32 * 0.44) / max_abs;
                draw_trace(&mut rgba, w, h, trace, cy, amp, [rgb[0], rgb[1], rgb[2], 255]);
            }
        }

        ThumbnailPixels::new(w as u32, h as u32, rgba)
    }
}

fn draw_sem_bars(rgba: &mut [u8], w: usize, h: usize, trace: &[f32], sem: f32, cy: f32, amp: f32, col: [u8; 4]) {
    let n = trace.len();
    let step = (n / 12).max(1);
    for i in (0..n).step_by(step) {
        let x = ((i as f32 / (n - 1) as f32) * (w - 1) as f32).round() as usize;
        let y_hi = (cy - (trace[i] + sem) * amp).round().clamp(0.0, (h - 1) as f32) as usize;
        let y_lo = (cy - (trace[i] - sem) * amp).round().clamp(0.0, (h - 1) as f32) as usize;
        for y in y_hi.min(y_lo)..=y_hi.max(y_lo) {
            blend(rgba, w, x, y, col);
        }
    }
}

fn draw_trace(rgba: &mut [u8], w: usize, h: usize, trace: &[f32], cy: f32, amp: f32, col: [u8; 4]) {
    let n = trace.len();
    let mut prev: Option<(i32, i32)> = None;
    for (i, &v) in trace.iter().enumerate() {
        let x = ((i as f32 / (n - 1) as f32) * (w - 1) as f32).round() as i32;
        let y = (cy - v * amp).round().clamp(0.0, (h - 1) as f32) as i32;
        if let Some((x0, y0)) = prev {
            draw_line(rgba, w, h, x0, y0, x, y, col);
        }
        prev = Some((x, y));
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_line(rgba: &mut [u8], w: usize, h: usize, x0: i32, y0: i32, x1: i32, y1: i32, col: [u8; 4]) {
    let steps = (x1 - x0).abs().max((y1 - y0).abs()).max(1);
    for s in 0..=steps {
        let t = s as f32 / steps as f32;
        let x = (x0 as f32 + (x1 - x0) as f32 * t).round() as i32;
        let y = (y0 as f32 + (y1 - y0) as f32 * t).round() as i32;
        if x >= 0 && y >= 0 && (x as usize) < w && (y as usize) < h {
            blend(rgba, w, x as usize, y as usize, col);
        }
    }
}

fn blend(rgba: &mut [u8], w: usize, x: usize, y: usize, col: [u8; 4]) {
    let idx = (y * w + x) * 4;
    let a = col[3] as u32;
    let inv = 255 - a;
    rgba[idx] = ((col[0] as u32 * a + rgba[idx] as u32 * inv) / 255) as u8;
    rgba[idx + 1] = ((col[1] as u32 * a + rgba[idx + 1] as u32 * inv) / 255) as u8;
    rgba[idx + 2] = ((col[2] as u32 * a + rgba[idx + 2] as u32 * inv) / 255) as u8;
    rgba[idx + 3] = rgba[idx + 3].max(col[3]);
}
