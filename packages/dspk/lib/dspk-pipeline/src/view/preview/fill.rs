//! Filling what a chain keeps between views: its tiles ([`TileStore`], the last op's samples)
//! and, in a browser, its pyramid.
//!
//! - Tiles: a thread of their own (off the browser) with a builder of the same chain (so the
//!   view's block stays the view's) computes the tiles of the window first, then ahead of it in
//!   the direction the clock plays ([`AHEAD_SECS`] at its speed) and a little behind. Paused, it
//!   waits until the views rest. Blocks a view computed with their samples on the host give
//!   their whole tiles for free ([`Preview::keep_tiles_of_block`]).
//! - Pyramid in a browser: no thread may wait for the device there, so each view asking for a
//!   window wider than the preview's tiles builds the pages nearest it for a moment
//!   ([`Preview::fill_pyramid_near`]), and is answered with what is built (the rest follows as it
//!   asks again).

#[cfg(not(target_family = "wasm"))]
use super::tiles::TILE_SAMPLES;
use super::tiles::TileStore;
use super::*;

/// Seconds of playback the tiles are computed ahead of the window (at 1×; more at a faster
/// speed).
pub const AHEAD_SECS: f64 = 1.0;
/// A play speed told longer ago than this is stale (the clock was paused).
#[cfg_attr(target_family = "wasm", allow(dead_code))]
const PLAYING_FRESH_SECS: f64 = 0.5;
/// The filler ends after this long with nothing to do (a view asking again starts it).
#[cfg(not(target_family = "wasm"))]
const IDLE_SECS: f64 = 2.0;
/// Tiles one filler pass computes, always (a pass of one size keeps the device's memory pool to
/// one size of buffers; passes of every size would each keep their own).
#[cfg(not(target_family = "wasm"))]
const PASS_TILES: u64 = 1;
/// Windows wider than this are the pyramid's: not tiled.
#[cfg_attr(target_family = "wasm", allow(dead_code))]
const MAX_TILED_SECS: f64 = 10.0;

/// What the views want of the tiles: the window last asked for, and the clock's speed.
#[derive(Clone)]
pub(super) struct TileWant {
    pub range: Range<u64>,
    pub speed: f64,
    pub told: Instant,
}

impl Default for TileWant {
    fn default() -> Self {
        Self { range: 0..0, speed: 0.0, told: Instant::now() }
    }
}

impl TileWant {
    #[cfg_attr(target_family = "wasm", allow(dead_code))]
    fn playing(&self) -> bool {
        self.speed > 0.0 && self.told.elapsed().as_secs_f64() < PLAYING_FRESH_SECS
    }
}

/// The missing tiles to compute next (consecutive, at most `max`): the window's, then ahead of
/// it (playing: [`AHEAD_SECS`] at its speed; paused: half a window), then half a window behind.
#[cfg_attr(target_family = "wasm", allow(dead_code))]
pub(super) fn next_tiles(tiles: &TileStore, want: &TileWant, rate: f64, max: usize) -> Option<Range<u64>> {
    let range = want.range.clone();
    let len = range.end.saturating_sub(range.start);
    if len == 0 || len as f64 > MAX_TILED_SECS * rate {
        return None;
    }
    let ahead = if want.playing() { (rate * AHEAD_SECS * want.speed.max(1.0)) as u64 + len } else { len / 2 };
    let window = tiles.tiles_of(&range);
    let after = tiles.tiles_of(&(range.end..range.end + ahead));
    let before = tiles.tiles_of(&(range.start.saturating_sub(len / 2)..range.start));
    // Never more than the store keeps (it would evict what it is about to need)
    let span = (after.end.max(window.end)).saturating_sub(before.start.min(window.start));
    let order: Vec<u64> = if span as usize > tiles.capacity() {
        window.collect()
    } else {
        window.chain(after).chain(before.rev()).collect()
    };
    let first = *order.iter().find(|&&t| !tiles.has(t))?;
    // Consecutive missing tiles among those wanted
    let mut last = first;
    while (last + 1 - first) < max as u64 && order.contains(&(last + 1)) && !tiles.has(last + 1) {
        last += 1;
    }
    Some(first..last + 1)
}

impl Preview {
    /// Keeps this chain's last-op output in `tiles` (see [`TileStore`]).
    pub fn attach_tiles(&self, tiles: Arc<TileStore>) {
        let _ = self.tiles.set(tiles);
    }

    pub fn tiles(&self) -> Option<&Arc<TileStore>> {
        self.tiles.get()
    }

    /// A view of `range` was asked for: its tiles (and those around it) are filled.
    pub fn want_tiles(&self, range: Range<u64>) {
        let Some(tiles) = self.tiles.get().cloned() else { return };
        lock_want(&self.tile_want).range = range;
        #[cfg(not(target_family = "wasm"))]
        self.start_tile_filler(tiles);
        #[cfg(target_family = "wasm")]
        let _ = tiles;
    }

    /// The clock plays at `speed` (seconds of recording a second): tiles are computed ahead.
    pub fn playing(&self, speed: f64) {
        let mut want = lock_want(&self.tile_want);
        want.speed = speed;
        want.told = Instant::now();
    }

    /// The whole tiles a block's host samples hold, kept (they were computed anyway).
    pub(super) fn keep_tiles_of_block(&self, region: &Range<u64>, data: &[f32]) {
        let Some(tiles) = self.tiles.get() else { return };
        let rows = self.out_channels.len();
        let m = (region.end - region.start) as usize;
        if rows == 0 || m == 0 || data.len() < rows * m || tiles.rows() != rows {
            return;
        }
        for t in tiles.tiles_of(region) {
            let tr = tiles.tile_range(t);
            if tr.start < region.start || tr.end > region.end || tiles.has(t) {
                continue;
            }
            let n = (tr.end - tr.start) as usize;
            let a = (tr.start - region.start) as usize;
            let mut v = Vec::with_capacity(rows * n);
            for r in 0..rows {
                v.extend_from_slice(&data[r * m + a..r * m + a + n]);
            }
            tiles.put(t, &v);
        }
    }

    /// Starts the tile filler unless it runs.
    #[cfg(not(target_family = "wasm"))]
    fn start_tile_filler(&self, tiles: Arc<TileStore>) {
        let Some(me) = self.me.get().cloned() else { return };
        if self.filling.swap(true, Ordering::SeqCst) {
            return;
        }
        let (want, cancel, filling) = (self.tile_want.clone(), self.pyramid_cancel.clone(), self.filling.clone());
        let spawned = std::thread::Builder::new().name("dspk-tiles".into()).spawn(move || {
            Self::fill_tiles(&me, &tiles, &want, &cancel);
            filling.store(false, Ordering::SeqCst);
        });
        if spawned.is_err() {
            self.filling.store(false, Ordering::SeqCst);
        }
    }

    /// The filler's loop: the next missing tiles, computed by a builder of this chain, kept.
    #[cfg(not(target_family = "wasm"))]
    fn fill_tiles(me: &Weak<Preview>, tiles: &TileStore, want: &Mutex<TileWant>, cancel: &AtomicBool) {
        let (source, group, stages, budget, rate) = {
            let Some(p) = me.upgrade() else { return };
            let rate = p.source.info().sample_rate_hz();
            (p.recipe.0.clone(), p.recipe.1.clone(), p.recipe.2.clone(), p.budget.clone(), rate)
        };
        let Ok(builder) = Preview::new(source, group, stages) else { return };
        // Exactly one pass of PASS_TILES tiles with its halo: one size of device buffers
        let need = builder.group.len()
            * ((PASS_TILES * TILE_SAMPLES) as usize + builder.halo.0 + builder.halo.1 + 2 * READ_GRID as usize);
        let builder = Arc::new(builder.with_budget(budget).with_max_values(need));
        Preview::register(&builder);
        let max = PASS_TILES as usize;
        let last_tile = tiles.total().div_ceil(TILE_SAMPLES).saturating_sub(1);
        let channels = builder.out_channels.clone();
        let mut idle = Instant::now();
        loop {
            if cancel.load(Ordering::Relaxed) || me.strong_count() == 0 {
                return;
            }
            let w = lock_want(want).clone();
            // Paused: the views first (a zoom or a pan computes its window itself)
            let viewing = VIEW_AT
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .is_some_and(|t| t.elapsed().as_secs_f64() < YIELD_TO_VIEWS_SECS);
            let next = if !w.playing() && viewing { None } else { next_tiles(tiles, &w, rate, max) };
            let Some(batch) = next else {
                if idle.elapsed().as_secs_f64() > IDLE_SECS {
                    return;
                }
                std::thread::sleep(std::time::Duration::from_millis(20));
                continue;
            };
            idle = Instant::now();
            // Always a whole pass (moved back from the recording's end), the kept tiles in it
            // skipped when stored
            let first = batch.start.min(last_tile.saturating_sub(PASS_TILES - 1));
            let batch = first..(first + PASS_TILES).min(last_tile + 1);
            let seg = tiles.tile_range(batch.start).start..tiles.tile_range(batch.end - 1).end;
            let n = (seg.end - seg.start) as usize;
            let mut out = vec![0.0f32; channels.len() * n];
            let made = cubecl::future::block_on(builder.warm_async(seg.clone(), false))
                .and_then(|()| builder.read(&channels, seg.clone(), false, &mut out));
            if let Err(e) = made {
                tracing::debug!("tiles {batch:?}: {e}");
                std::thread::sleep(std::time::Duration::from_millis(200));
                continue;
            }
            for t in batch.filter(|t| !tiles.has(*t)) {
                let tr = tiles.tile_range(t);
                let (a, m) = ((tr.start - seg.start) as usize, (tr.end - tr.start) as usize);
                let mut v = Vec::with_capacity(channels.len() * m);
                for r in 0..channels.len() {
                    v.extend_from_slice(&out[r * n + a..r * n + a + m]);
                }
                tiles.put(t, &v);
            }
        }
    }

    /// In a browser: builds the pyramid's unbuilt pages nearest `range` (one segment at a time,
    /// awaiting the device) for about `budget_ms`, and tells the listeners. What is not built yet
    /// is drawn empty and marked incomplete; the view asks again.
    #[cfg(target_family = "wasm")]
    pub(super) async fn fill_pyramid_near(&self, range: &Range<u64>, budget_ms: f64) {
        let Some(pyramid) = self.pyramid.get().cloned() else { return };
        let t0 = Instant::now();
        let (pages, page_samples, base) = (pyramid.pages(), pyramid.page_samples(), pyramid.base());
        let rows = self.out_channels.len();
        let fit = (self.max_values / self.group.len().max(1))
            .saturating_sub(self.halo.0 + self.halo.1 + 2 * READ_GRID as usize) as u64;
        let max_pages = (fit / page_samples).max(1);
        let (lo, hi) = (range.start / page_samples, range.end.div_ceil(page_samples).min(pages));
        let mid = ((range.start + range.end) / 2 / page_samples).min(pages.saturating_sub(1));
        while ms(t0) < budget_ms {
            // The unbuilt page of the window nearest its middle
            let first = (0..pages).find_map(|d| {
                [mid.checked_add(d), mid.checked_sub(d)]
                    .into_iter()
                    .flatten()
                    .find(|&p| p >= lo && p < hi && !pyramid.page_built(p))
            });
            let Some(first) = first else { return };
            let mut last = first;
            while last + 1 < hi && last + 1 - first < max_pages && !pyramid.page_built(last + 1) {
                last += 1;
            }
            let (start, end) = (pyramid.page_range(first).start, pyramid.page_range(last).end);
            let count = (end - start).div_ceil(base) as usize;
            let Ok(part) = self.reduce_buckets_async(start..end, base, count).await else { return };
            let mut off = 0usize;
            for page in first..=last {
                let n = pyramid.page_buckets(page);
                let mut page_rows = Vec::with_capacity(rows * n);
                for r in 0..rows {
                    page_rows.extend_from_slice(&part[r * count + off..r * count + off + n]);
                }
                let _ = pyramid.build_page_from_buckets(page, &page_rows);
                off += n;
            }
            let progress = Progress { filled: start..end, done: pyramid.done_samples(), total: pyramid.samples() };
            let snapshot: Vec<OnProgress> = self.listeners.lock().unwrap_or_else(|e| e.into_inner()).clone();
            for cb in snapshot {
                cb(progress.clone());
            }
        }
    }
}

fn lock_want(want: &Mutex<TileWant>) -> std::sync::MutexGuard<'_, TileWant> {
    want.lock().unwrap_or_else(|e| e.into_inner())
}

#[cfg(test)]
mod tests {
    use super::super::tiles::TILE_MEMORY_BYTES;
    use super::*;

    #[test]
    fn the_window_comes_first_then_ahead_while_playing() {
        let rate = 30_000.0;
        let tiles = TileStore::in_memory(4, 30 * 30_000, TILE_MEMORY_BYTES);
        let t = TILE_SAMPLES;
        let mut want = TileWant { range: 10 * t..12 * t, speed: 0.0, told: Instant::now() };
        assert_eq!(next_tiles(&tiles, &want, rate, 1), Some(10..11), "the window's first tile");
        for i in 10..12 {
            tiles.put(i, &vec![0.0; 4 * t as usize]);
        }
        // Paused: half a window ahead
        assert_eq!(next_tiles(&tiles, &want, rate, 8), Some(12..13));
        // Playing: a second ahead and more
        want.speed = 1.0;
        want.told = Instant::now();
        let ahead = next_tiles(&tiles, &want, rate, 64).unwrap();
        assert_eq!(ahead.start, 12);
        assert!(ahead.end >= 12 + (rate / t as f64) as u64, "{ahead:?}");
        // Too wide to tile: the pyramid's
        want.range = 0..(11.0 * rate) as u64;
        assert_eq!(next_tiles(&tiles, &want, rate, 8), None);
    }
}
