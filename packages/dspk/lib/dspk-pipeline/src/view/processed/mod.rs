//! Live preview of a view's op chain as a [`SignalBackend`]: the views are answered with the
//! recording processed on the device by [`Preview`](super::Preview) (window by window, cached), the
//! raw signal for channels outside the view's group and for windows zoomed out past
//! [`PREVIEW_MAX_VALUES`](super::PREVIEW_MAX_VALUES) ([`ProcessedSignal::covers`] tells the UI to say so).

use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use super::budget::DeviceBudget;
use super::preview::{InputCache, Preview, PreviewTimings};
use dspk::view::{Envelope, OnProgress, Progress, Pyramid, SignalBackend, View};
use dspk_ops::Stage;
use dspk_ops::base::{DspResult, RecordingInfo, RecordingSource, SampleFormat};

/// A view's signal with its op chain applied: [`Preview`] (dspk-pipeline) for the channels the
/// chain processes, the raw signal for the others and for windows too large to preview.
pub struct ProcessedSignal {
    raw: Arc<dyn SignalBackend>,
    preview: Arc<Preview>,
    /// Its files on disk, in use as long as it lives (a server's chains).
    #[cfg(not(target_family = "wasm"))]
    files: std::sync::OnceLock<super::drv_cache::DrvInUse>,
}

/// `preview` shared, entered in its device budget.
fn shared(preview: Preview) -> Arc<Preview> {
    let preview = Arc::new(preview);
    Preview::register(&preview);
    preview
}

impl ProcessedSignal {
    fn from_parts(raw: Arc<dyn SignalBackend>, preview: Arc<Preview>) -> Self {
        Self {
            raw,
            preview,
            #[cfg(not(target_family = "wasm"))]
            files: Default::default(),
        }
    }

    /// The preview of `stages` over `group` (the view's channels) of `source`; `raw` answers what
    /// is not processed (outside the group, or zoomed out past [`PREVIEW_MAX_VALUES`](super::PREVIEW_MAX_VALUES)).
    pub fn new(
        raw: Arc<dyn SignalBackend>,
        source: Arc<dyn RecordingSource>,
        group: Vec<usize>,
        stages: Vec<Stage>,
    ) -> DspResult<Self> {
        Ok(Self::from_parts(raw, shared(Preview::new(source, group, stages)?)))
    }

    /// [`Self::new`] reading the recording through `cache` (shared by a recording's chains: an
    /// edited chain over a window already uploaded does not read and upload it again), charged to
    /// `budget` instead of the process's device budget.
    pub fn with_budget(
        raw: Arc<dyn SignalBackend>,
        source: Arc<dyn RecordingSource>,
        group: Vec<usize>,
        stages: Vec<Stage>,
        cache: Arc<InputCache>,
        budget: Arc<DeviceBudget>,
    ) -> DspResult<Self> {
        Ok(Self::from_parts(
            raw,
            shared(Preview::new(source, group, stages)?.with_input_cache(cache).with_budget(budget)),
        ))
    }

    /// Attaches a resumable min/max [`Pyramid`] (mmapped `drv/<drv_uuid>_drv_<source>.minmax` or
    /// in-memory) to hold the final op's zoomed-out overview.
    pub fn attach_pyramid(&self, pyramid: Arc<Pyramid>) {
        self.preview.attach_pyramid(pyramid);
    }

    /// Keeps the last op's output in `tiles` ([`super::preview::TileStore`]): views and reads they
    /// cover need no device work.
    pub fn attach_tiles(&self, tiles: Arc<super::preview::TileStore>) {
        self.preview.attach_tiles(tiles);
    }

    /// Keeps `files` (its overview's and its tiles') in use as long as this signal lives.
    #[cfg(not(target_family = "wasm"))]
    pub(super) fn hold_files(&self, files: super::drv_cache::DrvInUse) {
        let _ = self.files.set(files);
    }

    /// Whether this chain's processed pyramid is built completely.
    pub fn overview_complete(&self) -> bool {
        self.preview.is_pyramid_complete()
    }

    /// A branch: `stages` run on `prefix`'s output on the device (the prefix is computed once for
    /// both, and nothing is read back in between). Its rows are the prefix's output rows.
    pub fn after(prefix: &ProcessedSignal, stages: Vec<Stage>) -> DspResult<Self> {
        Ok(Self::from_parts(prefix.raw.clone(), shared(Preview::after(prefix.preview.clone(), stages)?)))
    }

    /// Where the last view's time went (read, upload, chain, read back; per step in measuring
    /// mode, `DSPK_PREVIEW_TIMING=1`).
    pub fn last_timings(&self) -> PreviewTimings {
        self.preview.last_timings()
    }

    /// The same with blocks and tiles of at most `max_values` values ([`Preview::with_max_values`]).
    pub fn with_max_values(self, max_values: usize) -> Self {
        let preview =
            Arc::try_unwrap(self.preview).unwrap_or_else(|_| panic!("with_max_values before the signal is shared"));
        Self::from_parts(self.raw, shared(preview.with_max_values(max_values)))
    }

    /// The same, its samples sent to the device as `way` ([`PreviewInput`](super::PreviewInput)).
    pub fn with_input_way(self, way: super::PreviewInput) -> Self {
        let preview =
            Arc::try_unwrap(self.preview).unwrap_or_else(|_| panic!("with_input_way before the signal is shared"));
        Self::from_parts(self.raw, shared(preview.with_input_way(way)))
    }

    /// The same, its blocks leaving the workspace as `way` ([`BlockOutput`](super::BlockOutput)).
    pub fn with_output_way(self, way: super::BlockOutput) -> Self {
        let preview =
            Arc::try_unwrap(self.preview).unwrap_or_else(|_| panic!("with_output_way before the signal is shared"));
        Self::from_parts(self.raw, shared(preview.with_output_way(way)))
    }

    /// Stops this chain's background work (it was replaced by an edited chain).
    pub fn stop_background(&self) {
        self.preview.stop_background();
    }

    /// The source channel each output row stands for (the read channels through the reorders).
    pub fn out_channels(&self) -> &[usize] {
        self.preview.out_channels()
    }

    /// Whether a window of `samples` samples is previewed processed (else drawn raw).
    pub fn covers(&self, samples: u64) -> bool {
        self.preview.covers(samples)
    }

    /// Makes `view` ready without blocking on the device (a browser's engine worker, which may
    /// not wait for WebGPU): afterwards [`SignalBackend::view`] of it is served from the block
    /// this computed. Views drawn raw (zoomed out past the preview) need nothing.
    pub async fn warm_view_async(&self, view: &View) -> DspResult<()> {
        if tiles_serve(view) {
            self.preview.want_tiles(view.start..view.end);
            if self.preview.tiles().is_some_and(|t| t.covers(&(view.start..view.end))) {
                return Ok(());
            }
        }
        if !self.covers(view.samples()) {
            self.preview.want_overview(&(view.start..view.end));
            return Ok(());
        }
        // Zoomed out: reduced on the device, only the columns read back
        if view.samples() > view.width as u64 {
            return self.preview.columns_async(view.start..view.end, view.width).await.map(|_| ());
        }
        self.preview.warm_async(view.start..view.end, true).await
    }

    /// A zoomed-out `view` from the device's columns ([`Preview::columns_cancellable`]): the
    /// group's rows processed, the other channels' rows from the raw signal's view.
    fn columns_view(&self, view: &View, out: &mut Envelope, cancel: Option<&AtomicBool>) -> DspResult<()> {
        let width = view.width;
        let group = self.preview.columns_cancellable(view.start..view.end, width, cancel)?;
        let outs = self.preview.out_channels();
        let mut values = vec![[f32::NAN; 2]; view.channels.len() * width];
        let mut missing = Vec::new();
        for (k, c) in view.channels.iter().enumerate() {
            match outs.iter().position(|g| g == c) {
                Some(r) => values[k * width..(k + 1) * width].copy_from_slice(&group[r * width..(r + 1) * width]),
                None => missing.push(k),
            }
        }
        // A pyramid still being built leaves columns to fill in: the viewer asks again on progress
        let mut complete = self.preview.columns_complete();
        if !missing.is_empty() {
            let raw_view = View { channels: missing.iter().map(|&k| view.channels[k]).collect(), ..view.clone() };
            let mut raw = Envelope::Samples(Vec::new());
            self.raw.view(&raw_view, &mut raw)?;
            match raw {
                Envelope::Columns { values: rows, complete: c } => {
                    complete &= c;
                    for (i, &k) in missing.iter().enumerate() {
                        values[k * width..(k + 1) * width].copy_from_slice(&rows[i * width..(i + 1) * width]);
                    }
                }
                Envelope::Samples(_) => {
                    return Err(dspk_ops::base::DspError::ComputeError(
                        "a zoomed-out raw view answered samples".into(),
                    ));
                }
            }
        }
        *out = Envelope::Columns { values, complete };
        Ok(())
    }

    /// `channels` over `samples` (channel-major into `out`): processed rows for the group's
    /// channels, raw for the others.
    fn fill(&self, channels: &[usize], samples: Range<u64>, slack: bool, out: &mut [f32]) -> DspResult<()> {
        let n = (samples.end - samples.start) as usize;
        for k in self.preview.read(channels, samples.clone(), slack, out)? {
            self.raw.read(&[channels[k]], samples.clone(), &mut out[k * n..(k + 1) * n])?;
        }
        Ok(())
    }
}

impl ProcessedSignal {
    /// `channels` over `samples`, processed whatever the size (a branch reading this preview
    /// as its input: its halo makes the request larger than a view's).
    pub fn read_processed(&self, channels: &[usize], samples: Range<u64>, out: &mut [f32]) -> DspResult<()> {
        self.fill(channels, samples, false, out)
    }
}

/// A preview read as a recording (float32, unit gain): the input of a branch that shares its
/// first ops with another, so they are computed once (the branch runs only its own ops on it).
pub struct PreviewSource {
    preview: Arc<ProcessedSignal>,
    info: RecordingInfo,
}

impl PreviewSource {
    pub fn new(preview: Arc<ProcessedSignal>) -> Self {
        let mut info = preview.raw.info().clone();
        info.format = SampleFormat::F32;
        for c in &mut info.channels {
            c.gain = 1.0;
            c.offset = 0.0;
        }
        Self { preview, info }
    }
}

impl RecordingSource for PreviewSource {
    fn info(&self) -> &RecordingInfo {
        &self.info
    }

    fn read(&self, channels: &[usize], samples: Range<u64>, out: &mut [f32]) -> DspResult<()> {
        self.preview.read_processed(channels, samples, out)
    }
}

impl SignalBackend for ProcessedSignal {
    fn info(&self) -> &RecordingInfo {
        self.raw.info()
    }

    fn view(&self, view: &View, out: &mut Envelope) -> DspResult<()> {
        self.view_with_cancel(view, out, None)
    }

    fn view_cancellable(&self, view: &View, out: &mut Envelope, cancel: &AtomicBool) -> DspResult<()> {
        self.view_with_cancel(view, out, Some(cancel))
    }

    fn read(&self, channels: &[usize], samples: Range<u64>, out: &mut [f32]) -> DspResult<()> {
        if let Some(tiles) = self.preview.tiles() {
            let outs = self.preview.out_channels();
            if let Some(rows) = channels.iter().map(|c| outs.iter().position(|g| g == c)).collect::<Option<Vec<_>>>()
                && tiles.covers(&samples)
                && tiles.read(&rows, samples.clone(), out)
            {
                return Ok(());
            }
        }
        if !self.preview.fits_one_block(samples.end - samples.start) {
            return self.raw.read(channels, samples, out);
        }
        let slack = self.preview.is_pan(&samples);
        self.fill(channels, samples, slack, out)
    }

    fn keeps_windows(&self, len: u64, count: usize) -> bool {
        self.preview.keeps_windows(len, count) && self.info().channels.len() == self.preview.out_channels().len()
    }

    fn read_pieces(
        &self,
        channel: usize,
        window: Range<u64>,
        starts: &[u64],
        len: usize,
        out: &mut Vec<f32>,
    ) -> DspResult<bool> {
        self.preview.read_pieces(channel, window, starts, len, out)
    }

    fn read_ahead(&self, samples: Range<u64>) {
        self.preview.read_ahead(samples);
    }

    fn playing(&self, speed: f64) {
        self.preview.playing(speed);
    }

    fn focus(&self, sample: u64) {
        self.raw.focus(sample);
        self.preview.focus_pyramid(sample);
    }

    fn prepare(&self, start: u64, end: u64) -> DspResult<()> {
        self.raw.prepare(start, end)
    }

    fn progress(&self) -> Progress {
        self.preview.pyramid_progress().unwrap_or_else(|| self.raw.progress())
    }

    fn built(&self, columns: usize) -> Vec<bool> {
        self.preview.pyramid_built(columns).unwrap_or_else(|| self.raw.built(columns))
    }

    fn watch(&self, on_progress: OnProgress) {
        if self.preview.pyramid().is_some() {
            self.preview.watch(on_progress);
        } else {
            self.raw.watch(on_progress);
        }
    }
}

/// The most samples a column drawn from the tiles spans (the file pyramid's base: past it the
/// pyramid reads fewer values).
const TILED_MAX_PER_COLUMN: u64 = dspk::view::FILE_BASE;

/// Whether `view` is drawn from the chain's tiles where they are kept: one wider is the pyramid's
/// (fewer values to read than the tiles' buckets), so no tile is computed for it.
fn tiles_serve(view: &View) -> bool {
    view.samples() <= view.width as u64 * TILED_MAX_PER_COLUMN
}

impl ProcessedSignal {
    /// `view` drawn from the chain's tiles when they cover it and it shows only the group's
    /// channels (columns from the tiles' buckets or samples); false otherwise.
    fn view_from_tiles(&self, view: &View, out: &mut Envelope) -> DspResult<bool> {
        if !tiles_serve(view) {
            return Ok(false);
        }
        let Some(tiles) = self.preview.tiles() else { return Ok(false) };
        let range = view.start..view.end;
        let outs = self.preview.out_channels();
        let Some(rows) = view.channels.iter().map(|c| outs.iter().position(|g| g == c)).collect::<Option<Vec<_>>>()
        else {
            return Ok(false);
        };
        if rows.is_empty() || !tiles.covers(&range) {
            return Ok(false);
        }
        let n = view.samples() as usize;
        view.validate(self.info().channel_count(), self.info().samples)?;
        if n > view.width {
            let mut values = vec![[f32::NAN; 2]; rows.len() * view.width];
            if !tiles.columns(&rows, range, view.width, &mut values) {
                return Ok(false);
            }
            *out = Envelope::Columns { values, complete: true };
        } else {
            let mut samples = vec![0.0f32; rows.len() * n];
            if !tiles.read(&rows, range, &mut samples) {
                return Ok(false);
            }
            *out = Envelope::Samples(samples);
        }
        Ok(true)
    }

    fn view_with_cancel(&self, view: &View, out: &mut Envelope, cancel: Option<&AtomicBool>) -> DspResult<()> {
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            return Ok(());
        }
        let n = view.samples();
        // The last op's tiles: no device work for a window they cover
        if tiles_serve(view) {
            self.preview.want_tiles(view.start..view.end);
        }
        if self.view_from_tiles(view, out)? {
            return Ok(());
        }
        if !self.covers(n) {
            self.preview.want_overview(&(view.start..view.end));
            return self.raw.view(view, out);
        }
        view.validate(self.info().channel_count(), self.info().samples)?;
        let rows = view.channels.len();
        if n > view.width as u64 {
            return self.columns_view(view, out, cancel);
        }
        // Zoomed in: the samples themselves
        let mut samples = vec![0.0f32; rows * n as usize];
        self.fill(&view.channels, view.start..view.end, true, &mut samples)?;
        *out = Envelope::Samples(samples);
        Ok(())
    }
}

#[cfg(test)]
mod tests;
