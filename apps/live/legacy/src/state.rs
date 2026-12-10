//! UI-independent state model for `dspk-live`: Session setup, rolling `.bin` budget calculator,
//! global `Scroll | Sweep` mode, `Processed | Raw` stream tap selection, channel paging, and
//! non-destructive local Offline Ops.

use dspk_ops::base::SampleFormat;

/// Top-level views in `dspk-live` (matching Plan 1: Session | Live | Devices).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ActiveView {
    Session,
    #[default]
    Live,
    Devices,
}

/// Right-hand drawer tab on the Live screen.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RightPanel {
    #[default]
    Inspector,
    Processing,
    Revisions,
}

/// Global display flow mode across all time-based views (Traces, Heatmap, …).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DisplayMode {
    #[default]
    Scroll,
    Sweep,
}

/// Which tap stream the Engine transmits to the UI.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StreamTapMode {
    #[default]
    Processed,
    Raw,
}

/// Device lifecycle state displayed in the Menu Row & Status Bar.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LiveLifecycle {
    #[default]
    Idle,
    Preview,
    Recording,
    Finalizing,
    Faulted,
}

impl LiveLifecycle {
    pub fn label(self) -> &'static str {
        match self {
            Self::Idle => "Idle",
            Self::Preview => "Preview",
            Self::Recording => "Recording",
            Self::Finalizing => "Converting .bin -> .zarr",
            Self::Faulted => "Faulted",
        }
    }
}

/// Non-destructive local preview ops run in the UI without affecting the Engine or recording.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct OfflineOpsState {
    pub notch_60hz: bool,
    pub gaussian_smooth: bool,
    pub invert_polarity: bool,
}

impl OfflineOpsState {
    pub fn any_active(&self) -> bool {
        self.notch_60hz || self.gaussian_smooth || self.invert_polarity
    }
}

/// Live rolling `.bin` buffer & recording disk budget computed from duration, channels, rate, and dtype.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RollingBudget {
    pub rolling_bin_mb: f64,
    pub pyramid_mb: f64,
    pub raw_gb_per_hour: f64,
    pub zarr_gb_per_hour: f64,
}

impl RollingBudget {
    pub fn compute(channels: usize, sample_rate_hz: f64, format: SampleFormat, ring_seconds: f64) -> Self {
        let bps = format.bytes() as f64;
        let bytes_per_sec = channels as f64 * sample_rate_hz * bps;
        let rolling_bin_mb = (bytes_per_sec * ring_seconds) / (1024.0 * 1024.0);
        let pyramid_mb = (rolling_bin_mb / 128.0).max(0.1);
        let raw_gb_per_hour = (bytes_per_sec * 3600.0) / (1024.0 * 1024.0 * 1024.0);
        let zarr_gb_per_hour = raw_gb_per_hour / 2.9;
        Self { rolling_bin_mb, pyramid_mb, raw_gb_per_hour, zarr_gb_per_hour }
    }
}

/// Complete client-side UI state of `dspk-live`.
#[derive(Debug, Clone)]
pub struct LiveAppState {
    pub dark_theme: bool,
    pub active_view: ActiveView,
    pub right_panel: RightPanel,
    pub display_mode: DisplayMode,
    pub stream_tap: StreamTapMode,
    pub following: bool,
    pub view_head_sec: f64,
    pub live_head_sec: f64,
    pub window_sec: f64,
    pub ring_capacity_sec: f64,
    pub channels_total: usize,
    pub ch_start: usize,
    pub ch_count: usize,
    pub ch_step: usize,
    pub sample_rate_hz: f64,
    pub store_dtype: SampleFormat,
    pub delete_bin_after_zarr: bool,
    pub project_dir: String,
    pub session_label: String,
    pub gain_mult: f32,
    pub show_traces: bool,
    pub show_frame: bool,
    pub show_heatmap: bool,
    pub show_histogram: bool,
    pub live_subscribed: bool,
    pub offline_ops: OfflineOpsState,
    pub threshold_uv: i32,
}

impl Default for LiveAppState {
    fn default() -> Self {
        Self {
            dark_theme: true,
            active_view: ActiveView::Live,
            right_panel: RightPanel::Inspector,
            display_mode: DisplayMode::Scroll,
            stream_tap: StreamTapMode::Processed,
            following: true,
            view_head_sec: 0.0,
            live_head_sec: 0.0,
            window_sec: 2.0,
            ring_capacity_sec: 60.0,
            channels_total: 32,
            ch_start: 0,
            ch_count: 8,
            ch_step: 1,
            sample_rate_hz: 30_000.0,
            store_dtype: SampleFormat::I16,
            delete_bin_after_zarr: true,
            project_dir: "/data/projects/live-session".into(),
            session_label: "run_01".into(),
            gain_mult: 1.0,
            show_traces: true,
            show_frame: true,
            show_heatmap: true,
            show_histogram: false,
            live_subscribed: false,
            offline_ops: OfflineOpsState::default(),
            threshold_uv: -60,
        }
    }
}

impl LiveAppState {
    /// Zooms the visible window length smoothly (e.g. from mouse scroll wheel), clamped to `[0.05s, ring_capacity_sec]`.
    pub fn zoom_window(&mut self, factor: f64) {
        self.window_sec = (self.window_sec * factor).clamp(0.05, self.ring_capacity_sec.max(1.0));
    }

    /// Anchors the view to a historical timestamp (pausing follow-live).
    pub fn scrub_to(&mut self, target_sec: f64, recording: bool) {
        self.following = false;
        let min_sec = if recording { 0.0 } else { (self.live_head_sec - self.ring_capacity_sec).max(0.0) };
        self.view_head_sec = target_sec.clamp(min_sec, self.live_head_sec);
    }

    /// Snaps the cursor back to follow real time.
    pub fn follow_live(&mut self) {
        self.following = true;
        self.view_head_sec = self.live_head_sec;
    }

    pub fn behind_live_sec(&self) -> f64 {
        if self.following { 0.0 } else { (self.live_head_sec - self.view_head_sec).max(0.0) }
    }

    pub fn visible_channels(&self) -> Vec<usize> {
        (self.ch_start..self.channels_total).step_by(self.ch_step.max(1)).take(self.ch_count.max(1)).collect()
    }

    pub fn page_channels(&mut self, delta: isize) {
        let next = self.ch_start as isize + delta * self.ch_count as isize;
        let max_start = self.channels_total.saturating_sub(self.ch_count);
        self.ch_start = next.clamp(0, max_start as isize) as usize;
    }

    pub fn budget(&self) -> RollingBudget {
        RollingBudget::compute(self.channels_total, self.sample_rate_hz, self.store_dtype, self.ring_capacity_sec)
    }

    pub fn format_window(&self) -> String {
        if self.window_sec < 1.0 {
            format!("{:.0} ms", self.window_sec * 1000.0)
        } else {
            format!("{:.2} s", self.window_sec)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rolling_budget_computes_exact_bin_and_hourly_sizes() {
        let b = RollingBudget::compute(32, 30_000.0, SampleFormat::I16, 60.0);
        // 32 * 30_000 * 2 * 60 = 115_200_000 bytes = 109.863 MiB
        assert!((b.rolling_bin_mb - 109.863).abs() < 0.05);
        assert!(b.zarr_gb_per_hour < b.raw_gb_per_hour);
    }

    #[test]
    fn zoom_scrub_and_follow_live_behave_cleanly() {
        let mut s = LiveAppState { live_head_sec: 120.0, view_head_sec: 120.0, ..Default::default() };
        s.zoom_window(0.5);
        assert!((s.window_sec - 1.0).abs() < 1e-6);
        // Recording allows scrubbing all the way back to t = 0.0
        s.scrub_to(5.0, true);
        assert!(!s.following);
        assert!((s.view_head_sec - 5.0).abs() < 1e-6);
        assert!((s.behind_live_sec() - 115.0).abs() < 1e-6);
        s.follow_live();
        assert!(s.following);
        assert_eq!(s.behind_live_sec(), 0.0);
    }
}
