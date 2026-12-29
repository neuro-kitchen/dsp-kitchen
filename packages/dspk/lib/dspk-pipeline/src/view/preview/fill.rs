//! Filling a chain's tiles ([`TileStore`], the last op's samples) between views, off the browser: a
//! thread of its own with a builder of the same chain (so the view's block stays the view's)
//! computes the tiles of the window first, then ahead of it in the direction the clock plays
//! ([`AHEAD_SECS`] at its speed) and a little behind. Paused, it waits until the views rest. Blocks
//! a view computed with their samples on the host give their whole tiles for free
//! ([`Preview::keep_tiles_of_block`]).

use kitchen_threads::lock;

use super::background::view_drawn;
#[cfg(not(target_family = "wasm"))]
use super::background::{Failures, views_active};
use super::*;

/// Seconds of playback the tiles are computed ahead of the window (at 1×; more at a faster
/// speed).
#[cfg(not(target_family = "wasm"))]
const AHEAD_SECS: f64 = 1.0;
/// A play speed told, or a window asked for, longer ago than this is stale.
const PLAYING_FRESH_SECS: f64 = 0.5;
/// The filler ends after this long with nothing to do (a view asking again starts it).
#[cfg(not(target_family = "wasm"))]
const IDLE_SECS: f64 = 2.0;
/// Windows wider than this are the pyramid's: not tiled.
#[cfg(not(target_family = "wasm"))]
const MAX_TILED_SECS: f64 = 10.0;

/// What the views want of the tiles: the window last asked for, and the clock's speed.
#[derive(Clone, Default)]
pub(super) struct TileWant {
    range: Range<u64>,
    asked: Option<Instant>,
    speed: f64,
    told: Option<Instant>,
}

impl TileWant {
    fn playing(&self) -> bool {
        self.speed > 0.0 && is_fresh(self.told)
    }

    /// Whether the clock plays over a window drawn from the tiles.
    fn plays_tiles(&self) -> bool {
        self.playing() && is_fresh(self.asked)
    }
}

fn is_fresh(at: Option<Instant>) -> bool {
    at.is_some_and(|t| t.elapsed().as_secs_f64() < PLAYING_FRESH_SECS)
}

/// The missing tile to compute next: the window's, then ahead of it (playing: [`AHEAD_SECS`] at
/// its speed; paused: half a window), then half a window behind. None for a window of more tiles
/// than the store keeps (each one computed would evict another it needs).
#[cfg(not(target_family = "wasm"))]
fn next_tile(tiles: &TileStore, want: &TileWant, rate: f64) -> Option<u64> {
    let range = want.range.clone();
    let len = range.end.saturating_sub(range.start);
    if len == 0 || len as f64 > MAX_TILED_SECS * rate {
        return None;
    }
    let window = tiles.tiles_of(&range);
    if window.end - window.start > tiles.capacity() as u64 {
        return None;
    }
    let ahead = if want.playing() { (rate * AHEAD_SECS * want.speed.max(1.0)) as u64 + len } else { len / 2 };
    let after = tiles.tiles_of(&(range.end..range.end + ahead));
    let before = tiles.tiles_of(&(range.start.saturating_sub(len / 2)..range.start));
    // Never more than the store keeps (it would evict what it is about to need)
    let span = (after.end.max(window.end)).saturating_sub(before.start.min(window.start));
    let (after, before) = if span as usize > tiles.capacity() { (0..0, 0..0) } else { (after, before) };
    window.chain(after).chain(before.rev()).find(|&t| !tiles.has(t))
}

impl Preview {
    /// Keeps this chain's last-op output in `tiles` (see [`TileStore`]).
    pub fn attach_tiles(&self, tiles: Arc<TileStore>) {
        let _ = self.tiles.set(tiles);
    }

    pub fn tiles(&self) -> Option<&Arc<TileStore>> {
        self.tiles.get()
    }

    /// A view of `range` that the tiles would serve was asked for: they (and those around it) are
    /// filled. A wider view leaves them as they are (the filler ends with the window it has).
    pub fn want_tiles(&self, range: Range<u64>) {
        let Some(tiles) = self.tiles.get().cloned() else { return };
        {
            let mut want = lock(&self.tile_want);
            want.range = range;
            want.asked = Some(Instant::now());
        }
        #[cfg(not(target_family = "wasm"))]
        self.start_tile_filler(tiles);
        #[cfg(target_family = "wasm")]
        let _ = tiles;
    }

    /// The clock plays at `speed` (seconds of recording a second): tiles are computed ahead. A
    /// window drawn from them uses no device, so it is told here that the views are at work: the
    /// overview builders wait (not while the window is the overview's own to fill).
    pub fn playing(&self, speed: f64) {
        let mut want = lock(&self.tile_want);
        want.speed = speed;
        want.told = Some(Instant::now());
        if want.plays_tiles() {
            view_drawn();
        }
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
        if self.tiles_failed.load(Ordering::SeqCst) || self.filling.swap(true, Ordering::SeqCst) {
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

    /// The filler's loop: the next missing tile, computed by a builder of this chain, kept.
    #[cfg(not(target_family = "wasm"))]
    fn fill_tiles(me: &Weak<Preview>, tiles: &TileStore, want: &Mutex<TileWant>, cancel: &AtomicBool) {
        let (source, group, stages, budget, rate) = {
            let Some(p) = me.upgrade() else { return };
            let rate = p.source.info().sample_rate_hz();
            (p.recipe.0.clone(), p.recipe.1.clone(), p.recipe.2.clone(), p.budget.clone(), rate)
        };
        let Ok(builder) = Preview::new(source, group, stages) else { return };
        // Exactly one tile with its halo: one size of device buffers
        let need = builder.block_values(TILE_SAMPLES);
        let builder = Arc::new(builder.with_budget(budget).with_max_values(need));
        Preview::register(&builder);
        let channels = builder.out_channels.clone();
        let mut out = Vec::new();
        let mut failures = Failures::default();
        let mut idle = Instant::now();
        while !cancel.load(Ordering::Relaxed) && me.strong_count() > 0 {
            let w = lock(want).clone();
            // Paused: the views first (a zoom or a pan computes its window itself)
            let next = if !w.playing() && views_active() { None } else { next_tile(tiles, &w, rate) };
            let Some(tile) = next else {
                if idle.elapsed().as_secs_f64() > IDLE_SECS {
                    return;
                }
                std::thread::sleep(std::time::Duration::from_millis(20));
                continue;
            };
            idle = Instant::now();
            let range = tiles.tile_range(tile);
            out.resize(channels.len() * (range.end - range.start) as usize, 0.0f32);
            let made = cubecl::future::block_on(builder.warm_async(range.clone(), false))
                .and_then(|()| builder.read(&channels, range, false, &mut out));
            match made {
                Ok(_) => {
                    failures.clear();
                    tiles.put(tile, &out);
                }
                Err(e) => {
                    tracing::debug!("tile {tile}: {e}");
                    let Some(wait) = failures.retry_in(&e) else {
                        if let Some(p) = me.upgrade() {
                            p.give_up(&p.tiles_failed, "tile filler", &e);
                        }
                        return;
                    };
                    std::thread::sleep(wait);
                }
            }
        }
    }
}

#[cfg(all(test, not(target_family = "wasm")))]
mod tests {
    use super::super::tiles::{TILE_MEMORY_BYTES, slot_bytes};
    use super::*;

    const RATE: f64 = 30_000.0;

    fn put(tiles: &TileStore, t: u64) {
        let r = tiles.tile_range(t);
        tiles.put(t, &vec![0.0; tiles.rows() * (r.end - r.start) as usize]);
    }

    #[test]
    fn the_window_comes_first_then_ahead_while_playing() {
        let tiles = TileStore::in_memory(4, 30 * 30_000, TILE_MEMORY_BYTES);
        let t = TILE_SAMPLES;
        let mut want = TileWant { range: 10 * t..12 * t, ..Default::default() };
        assert_eq!(next_tile(&tiles, &want, RATE), Some(10), "the window's first tile");
        put(&tiles, 10);
        put(&tiles, 11);
        // Paused: half a window ahead, then half a window behind
        assert_eq!(next_tile(&tiles, &want, RATE), Some(12));
        put(&tiles, 12);
        assert_eq!(next_tile(&tiles, &want, RATE), Some(9));
        // Playing: a second ahead and more
        want.speed = 1.0;
        want.told = Some(Instant::now());
        for ahead in 13..12 + (RATE / t as f64) as u64 {
            assert_eq!(next_tile(&tiles, &want, RATE), Some(ahead));
            put(&tiles, ahead);
        }
        // Too wide to tile: the pyramid's
        want.range = 0..(11.0 * RATE) as u64;
        assert_eq!(next_tile(&tiles, &want, RATE), None);
    }

    #[test]
    fn a_window_of_more_tiles_than_the_store_keeps_is_not_tiled() {
        let t = TILE_SAMPLES;
        let tiles = TileStore::in_memory(4, 100 * t, 2 * slot_bytes(4));
        assert_eq!(tiles.capacity(), 2);
        let mut want = TileWant { range: 10 * t..12 * t, ..Default::default() };
        assert_eq!(next_tile(&tiles, &want, RATE), Some(10));
        put(&tiles, 10);
        put(&tiles, 11);
        assert_eq!(next_tile(&tiles, &want, RATE), None, "nothing around it: no room");
        want.range = 10 * t..13 * t;
        assert_eq!(next_tile(&tiles, &want, RATE), None);
    }

    #[test]
    fn the_overview_waits_only_while_the_tiles_are_played() {
        let now = Some(Instant::now());
        let playing = TileWant { range: 0..10, asked: now, speed: 1.0, told: now };
        assert!(playing.plays_tiles());
        assert!(!TileWant { speed: 0.0, ..playing.clone() }.plays_tiles(), "paused");
        // Zoomed out while playing: the window is the overview's, no tile is asked for
        assert!(!TileWant { asked: None, ..playing }.plays_tiles());
    }
}
