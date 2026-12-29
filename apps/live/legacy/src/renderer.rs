//! Pure-Rust BGRA rasterizer for live Traces, Heatmap, and Offline Op Amplitude Histogram,
//! producing `Arc<gpui_kit::RenderImage>` directly from `UiRollingRing` BinMax columns.

use std::sync::Arc;

use gpui_kit::RenderImage;

use crate::state::{DisplayMode, OfflineOpsState};

/// Okabe–Ito colorblind-safe data palette (BGRA order for GPUI RenderImage).
const DATA_BGRA: [[u8; 4]; 6] = [
    [0xb2, 0x72, 0x00, 0xff], // #0072b2 blue
    [0x00, 0x9f, 0xe6, 0xff], // #e69f00 orange
    [0x73, 0x9e, 0x00, 0xff], // #009e73 bluish green
    [0xa7, 0x79, 0xcc, 0xff], // #cc79a7 reddish purple
    [0xe9, 0xb4, 0x56, 0xff], // #56b4e9 sky blue
    [0x00, 0x5e, 0xd5, 0xff], // #d55e00 vermillion
];

fn set_px(buf: &mut [u8], w: usize, h: usize, x: usize, y: usize, bgra: [u8; 4]) {
    if x < w && y < h {
        let i = (y * w + x) * 4;
        buf[i..i + 4].copy_from_slice(&bgra);
    }
}

fn fill_bg(buf: &mut [u8], dark: bool) {
    let bg: [u8; 4] = if dark { [0x11, 0x0f, 0x0e, 0xff] } else { [0xff, 0xff, 0xff, 0xff] };
    for px in buf.chunks_exact_mut(4) {
        px.copy_from_slice(&bg);
    }
}

fn to_render_image(w: u32, h: u32, bgra: Vec<u8>) -> Option<Arc<RenderImage>> {
    let img = image::RgbaImage::from_raw(w, h, bgra)?;
    Some(Arc::new(RenderImage::new(vec![image::Frame::new(img)])))
}

/// Rasterizes BinMax `(min, max)` columns (`channels × width`) into a live Traces `RenderImage`.
pub fn render_traces_image(
    binmax: &[(f32, f32)],
    channels: usize,
    width: usize,
    height: usize,
    gain_mult: f32,
    dark: bool,
    mode: DisplayMode,
    sweep_frac: f32,
    offline: OfflineOpsState,
) -> Option<Arc<RenderImage>> {
    if channels == 0 || width == 0 || height == 0 || binmax.len() < channels * width {
        return None;
    }
    let mut buf = vec![0u8; width * height * 4];
    fill_bg(&mut buf, dark);

    let grid: [u8; 4] = if dark { [0x2b, 0x26, 0x23, 0xff] } else { [0xef, 0xec, 0xe9, 0xff] };
    for i in 1..5 {
        let x = (width * i) / 5;
        for y in 0..height {
            set_px(&mut buf, width, height, x, y, grid);
        }
    }

    let row_h = height as f32 / channels as f32;
    let scale = (row_h * 0.40 * gain_mult) / 110.0;
    let sweep_x = (sweep_frac.clamp(0.0, 1.0) * width as f32) as usize;

    for c in 0..channels {
        let cy = (c as f32 + 0.5) * row_h;
        let col = DATA_BGRA[c % DATA_BGRA.len()];
        let row = &binmax[c * width..(c + 1) * width];
        for x in 0..width {
            if mode == DisplayMode::Sweep && x.abs_diff(sweep_x) < 6 {
                continue;
            }
            let (mut lo, mut hi) = row[x];
            if offline.gaussian_smooth && x > 0 && x + 1 < width {
                lo = 0.25 * row[x - 1].0 + 0.5 * lo + 0.25 * row[x + 1].0;
                hi = 0.25 * row[x - 1].1 + 0.5 * hi + 0.25 * row[x + 1].1;
            }
            if offline.invert_polarity {
                (lo, hi) = (-hi, -lo);
            }
            let y0 = (cy - hi * scale).clamp(0.0, (height - 1) as f32) as usize;
            let y1 = (cy - lo * scale).clamp(0.0, (height - 1) as f32) as usize;
            let (ya, yb) = (y0.min(y1), y0.max(y1));
            for y in ya..=yb {
                set_px(&mut buf, width, height, x, y, col);
            }
        }
    }

    if mode == DisplayMode::Sweep {
        let cursor: [u8; 4] = if dark { [0x6b, 0xf2, 0xc6, 0xff] } else { [0x12, 0x62, 0x3f, 0xff] };
        for y in 0..height {
            set_px(&mut buf, width, height, sweep_x, y, cursor);
        }
    }

    to_render_image(width as u32, height as u32, buf)
}

/// Rasterizes BinMax `(min, max)` columns into a channels × time Heatmap `RenderImage`.
pub fn render_heatmap_image(
    binmax: &[(f32, f32)],
    channels: usize,
    width: usize,
    height: usize,
    dark: bool,
    mode: DisplayMode,
    sweep_frac: f32,
) -> Option<Arc<RenderImage>> {
    if channels == 0 || width == 0 || height == 0 || binmax.len() < channels * width {
        return None;
    }
    let mut buf = vec![0u8; width * height * 4];
    fill_bg(&mut buf, dark);
    let sweep_x = (sweep_frac.clamp(0.0, 1.0) * width as f32) as usize;

    for y in 0..height {
        let c = (y * channels) / height;
        let row = &binmax[c * width..(c + 1) * width];
        for x in 0..width {
            if mode == DisplayMode::Sweep && x.abs_diff(sweep_x) < 6 {
                continue;
            }
            let (lo, hi) = row[x];
            let mag = (lo.abs().max(hi.abs()) / 95.0).clamp(0.0, 1.0);
            if mag > 0.12 {
                let b = (210.0 * mag) as u8;
                let g = (130.0 * mag) as u8;
                let r = (45.0 * mag) as u8;
                set_px(&mut buf, width, height, x, y, [b, g, r, 0xff]);
            }
        }
    }
    to_render_image(width as u32, height as u32, buf)
}

/// Rasterizes an Offline Op Amplitude Histogram (`bins` counts) into a `RenderImage`.
pub fn render_histogram_image(counts: &[u32], width: usize, height: usize, dark: bool) -> Option<Arc<RenderImage>> {
    if counts.is_empty() || width == 0 || height == 0 {
        return None;
    }
    let mut buf = vec![0u8; width * height * 4];
    fill_bg(&mut buf, dark);
    let max_c = counts.iter().copied().max().unwrap_or(1).max(1) as f32;
    let bar_col: [u8; 4] = if dark { [0xff, 0xa8, 0x7f, 0xff] } else { [0xb3, 0x5f, 0x2f, 0xff] };
    let n = counts.len();
    for (i, &c) in counts.iter().enumerate() {
        let x0 = (i * width) / n;
        let x1 = (((i + 1) * width) / n).saturating_sub(1).max(x0);
        let bh = ((c as f32 / max_c) * (height.saturating_sub(8)) as f32) as usize;
        for x in x0..=x1.min(width - 1) {
            for y in height.saturating_sub(bh)..height {
                set_px(&mut buf, width, height, x, y, bar_col);
            }
        }
    }
    to_render_image(width as u32, height as u32, buf)
}
