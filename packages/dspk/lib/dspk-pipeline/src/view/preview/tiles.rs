//! The last op's output, kept: fixed tiles of processed samples (every row of the chain's group
//! over [`TILE_SAMPLES`] samples, after the trailing ops), each with its min/max per
//! [`BUCKET`] samples. A view whose window the tiles cover is drawn from them with no device
//! work: playback, scrubbing back, zooms between one bucket and the pyramid's base, and the next
//! session (on disk).
//!
//! - Each tile is computed with the chain's settling halo, so it equals processing the whole
//!   recording (as every block does).
//! - A playback buffer, not a copy of the recording: a ring of at most [`TILE_DISK_BYTES`] on
//!   disk (about 20 s of 385 channels) or [`TILE_MEMORY_BYTES`] in memory, whatever the
//!   recording's length; full, the tile used longest ago gives its slot. A ten-hour recording
//!   costs what a minute does.
//! - On disk (a named derived chain): `drv/<drv_id>_drv_<source>.tiles`, memory-mapped, beside
//!   its `.minmax`, created sparse (only tiles written take room). Its header holds the chain's
//!   signature; another chain makes it anew. One store at a time writes a file (it is locked): a
//!   second one of the same chain is refused, and its caller keeps its tiles in memory.
//! - In memory: an unnamed chain, a browser.
//! - Values are float32, exactly what the chain computes (fidelity over room). The file is
//!   little-endian, as every machine the apps run on.

use std::collections::HashMap;
use std::ops::Range;
#[cfg(not(target_family = "wasm"))]
use std::path::Path;
use std::sync::Mutex;

use kitchen_threads::lock;

/// Samples of one tile (≈ 0.27 s at 30 kHz). A multiple of [`BUCKET`].
pub const TILE_SAMPLES: u64 = 8192;
/// Samples of one min/max bucket of a tile.
pub const BUCKET: usize = 16;
/// The most a chain's tile file holds.
#[cfg(not(target_family = "wasm"))]
pub const TILE_DISK_BYTES: u64 = 1 << 30;
/// The most a chain's tiles hold in memory.
pub const TILE_MEMORY_BYTES: u64 = 128 << 20;

#[cfg(not(target_family = "wasm"))]
const MAGIC: &[u8; 8] = b"DSPKTIL1";
#[cfg(not(target_family = "wasm"))]
const HEADER: usize = 4096;

/// Where the slots live.
enum Data {
    Memory(Vec<Vec<f32>>),
    #[cfg(not(target_family = "wasm"))]
    File {
        map: memmap2::MmapMut,
        table_at: usize,
        slots_at: usize,
        /// Locked as long as the store lives.
        _file: std::fs::File,
    },
}

struct Inner {
    /// Tile → slot.
    slot_of: HashMap<u64, usize>,
    /// Slot → tile + 1 (0: empty).
    tile_in: Vec<u64>,
    /// Slot → when it was last used.
    used: Vec<u64>,
    tick: u64,
    data: Data,
}

/// The processed tiles of one chain.
pub struct TileStore {
    rows: usize,
    total: u64,
    capacity: usize,
    inner: Mutex<Inner>,
}

/// Floats of one slot: the samples, then the buckets' `[min, max]`.
fn slot_floats(rows: usize) -> usize {
    rows * TILE_SAMPLES as usize + rows * (TILE_SAMPLES as usize / BUCKET) * 2
}

/// Bytes of one slot.
pub(super) fn slot_bytes(rows: usize) -> u64 {
    (slot_floats(rows) * 4) as u64
}

/// Locks a tile file for one store (until the file is closed). Where files cannot be locked (some
/// network drives) it is used as it is.
#[cfg(not(target_family = "wasm"))]
fn lock_file(file: &std::fs::File) -> std::io::Result<()> {
    match file.try_lock() {
        Ok(()) => Ok(()),
        Err(std::fs::TryLockError::Error(e)) if e.kind() == std::io::ErrorKind::Unsupported => Ok(()),
        Err(e) => Err(e.into()),
    }
}

impl TileStore {
    /// Tiles of `rows` rows over `total` samples, in memory (at most `bytes`).
    pub fn in_memory(rows: usize, total: u64, bytes: u64) -> Self {
        let capacity = Self::capacity_for(rows, total, bytes);
        Self {
            rows,
            total,
            capacity,
            inner: Mutex::new(Inner {
                slot_of: HashMap::new(),
                tile_in: vec![0; capacity],
                used: vec![0; capacity],
                tick: 0,
                data: Data::Memory(vec![Vec::new(); capacity]),
            }),
        }
    }

    fn capacity_for(rows: usize, total: u64, bytes: u64) -> usize {
        let per = slot_bytes(rows.max(1));
        let tiles = total.div_ceil(TILE_SAMPLES).max(1);
        ((bytes / per).max(1)).min(tiles) as usize
    }

    /// The tile file at `path` for the chain `signature` (opened as it is when it is that chain's
    /// and the same shape, made anew otherwise). Refused ([`std::io::ErrorKind::WouldBlock`]) while
    /// another store of the same chain has it.
    #[cfg(not(target_family = "wasm"))]
    pub fn open_file(path: &Path, signature: &[u8; 32], rows: usize, total: u64, bytes: u64) -> std::io::Result<Self> {
        use std::io::{Read as _, Seek as _, Write as _};
        let capacity = Self::capacity_for(rows, total, bytes);
        let table_at = HEADER;
        let slots_at = (table_at + capacity * 8).div_ceil(HEADER) * HEADER;
        let size = (slots_at + capacity * slot_floats(rows) * 4) as u64;
        let mut header = vec![0u8; HEADER];
        header[..8].copy_from_slice(MAGIC);
        header[8..40].copy_from_slice(signature);
        header[40..48].copy_from_slice(&(rows as u64).to_le_bytes());
        header[48..56].copy_from_slice(&total.to_le_bytes());
        header[56..64].copy_from_slice(&(capacity as u64).to_le_bytes());
        header[64..72].copy_from_slice(&TILE_SAMPLES.to_le_bytes());
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let open = || std::fs::OpenOptions::new().read(true).write(true).create(true).truncate(false).open(path);
        let mut file = open()?;
        let mut found = vec![0u8; HEADER];
        let same = file.read_exact(&mut found).is_ok() && found == header && file.metadata()?.len() == size;
        if same {
            lock_file(&file)?;
        } else {
            // Another chain, shape or version: made anew (sparse: written tiles take room). The
            // old file is unlinked, never truncated: a chain being replaced may still map it
            drop(file);
            std::fs::remove_file(path)
                .or_else(|e| if e.kind() == std::io::ErrorKind::NotFound { Ok(()) } else { Err(e) })?;
            file = open()?;
            lock_file(&file)?;
            file.set_len(size)?;
            file.seek(std::io::SeekFrom::Start(0))?;
            file.write_all(&header)?;
            file.flush()?;
        }
        // SAFETY: the file is this store's alone (locked until it is dropped); it is unlinked, never
        // truncated, while mapped
        let map = unsafe { memmap2::MmapMut::map_mut(&file)? };
        let mut slot_of = HashMap::new();
        let mut tile_in = vec![0u64; capacity];
        for (slot, entry) in tile_in.iter_mut().enumerate() {
            let at = table_at + slot * 8;
            let t = u64::from_le_bytes(map[at..at + 8].try_into().expect("8 bytes"));
            if t > 0 {
                slot_of.insert(t - 1, slot);
                *entry = t;
            }
        }
        Ok(Self {
            rows,
            total,
            capacity,
            inner: Mutex::new(Inner {
                slot_of,
                tile_in,
                used: vec![0; capacity],
                tick: 0,
                data: Data::File { map, table_at, slots_at, _file: file },
            }),
        })
    }

    /// Rows of a tile.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Tiles the store keeps at most.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Samples of the recording.
    pub fn total(&self) -> u64 {
        self.total
    }

    /// The tiles `range` touches.
    pub fn tiles_of(&self, range: &Range<u64>) -> Range<u64> {
        let end = range.end.min(self.total);
        if range.start >= end {
            return 0..0;
        }
        range.start / TILE_SAMPLES..end.div_ceil(TILE_SAMPLES)
    }

    /// The samples of tile `t`.
    pub fn tile_range(&self, t: u64) -> Range<u64> {
        t * TILE_SAMPLES..((t + 1) * TILE_SAMPLES).min(self.total)
    }

    pub fn has(&self, t: u64) -> bool {
        lock(&self.inner).slot_of.contains_key(&t)
    }

    /// Whether every tile of `range` is kept.
    pub fn covers(&self, range: &Range<u64>) -> bool {
        let tiles = self.tiles_of(range);
        if tiles.is_empty() {
            return false;
        }
        let inner = lock(&self.inner);
        tiles.clone().all(|t| inner.slot_of.contains_key(&t)) && tiles.end - tiles.start <= self.capacity as u64
    }

    /// Tiles kept.
    pub fn len(&self) -> usize {
        lock(&self.inner).slot_of.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Keeps tile `t`: `samples`, its rows channel-major over the tile's samples.
    pub fn put(&self, t: u64, samples: &[f32]) {
        let n = (self.tile_range(t).end - self.tile_range(t).start) as usize;
        if n == 0 || samples.len() != self.rows * n {
            return;
        }
        let (rows, cap) = (self.rows, TILE_SAMPLES as usize);
        let buckets = cap / BUCKET;
        let mut slot_data = vec![0.0f32; slot_floats(rows)];
        for r in 0..rows {
            let row = &samples[r * n..(r + 1) * n];
            slot_data[r * cap..r * cap + n].copy_from_slice(row);
            for b in 0..buckets {
                let part = row.get(b * BUCKET..((b + 1) * BUCKET).min(n)).unwrap_or(&[]);
                let (lo, hi) = part.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(a, z), &v| (a.min(v), z.max(v)));
                let at = rows * cap + (r * buckets + b) * 2;
                slot_data[at] = lo;
                slot_data[at + 1] = hi;
            }
        }
        let mut inner = lock(&self.inner);
        inner.tick += 1;
        let tick = inner.tick;
        let slot = match inner.slot_of.get(&t) {
            Some(&s) => s,
            None => match inner.tile_in.iter().position(|&x| x == 0) {
                Some(s) => s,
                None => {
                    // The tile used longest ago gives its slot
                    let s = (0..self.capacity).min_by_key(|&s| inner.used[s]).unwrap_or(0);
                    let old = inner.tile_in[s] - 1;
                    inner.slot_of.remove(&old);
                    s
                }
            },
        };
        match &mut inner.data {
            Data::Memory(slots) => slots[slot] = slot_data,
            #[cfg(not(target_family = "wasm"))]
            Data::File { map, table_at, slots_at, .. } => {
                let (table_at, slots_at) = (*table_at, *slots_at);
                // The slot's table entry is cleared first and set last: a crash in between
                // leaves it empty, never a tile with another's samples
                map[table_at + slot * 8..table_at + slot * 8 + 8].copy_from_slice(&0u64.to_le_bytes());
                let at = slots_at + slot * slot_floats(rows) * 4;
                // One copy (the file is little-endian, as the machine)
                // SAFETY: f32 has no padding; the bytes are read back as f32 by `with_tile`
                let bytes = unsafe { std::slice::from_raw_parts(slot_data.as_ptr().cast::<u8>(), slot_data.len() * 4) };
                map[at..at + bytes.len()].copy_from_slice(bytes);
                map[table_at + slot * 8..table_at + slot * 8 + 8].copy_from_slice(&(t + 1).to_le_bytes());
            }
        }
        inner.tile_in[slot] = t + 1;
        inner.used[slot] = tick;
        inner.slot_of.insert(t, slot);
    }

    /// Runs `f` on tile `t`'s slot floats (and marks it used); `None` when it is not kept.
    fn with_tile<R>(&self, inner: &mut Inner, t: u64, f: impl FnOnce(&[f32]) -> R) -> Option<R> {
        let slot = *inner.slot_of.get(&t)?;
        inner.tick += 1;
        inner.used[slot] = inner.tick;
        match &inner.data {
            Data::Memory(slots) => Some(f(&slots[slot])),
            #[cfg(not(target_family = "wasm"))]
            Data::File { map, slots_at, .. } => {
                let floats = slot_floats(self.rows);
                let at = slots_at + slot * floats * 4;
                let bytes = &map[at..at + floats * 4];
                // SAFETY: the map is page-aligned and `at` a multiple of 4: aligned for f32; the
                // file is little-endian, as the machine
                let values = unsafe { std::slice::from_raw_parts(bytes.as_ptr().cast::<f32>(), floats) };
                Some(f(values))
            }
        }
    }

    /// Rows `rows` (indices of the store's rows) over `range`, channel-major into `out`; false
    /// (and `out` partly written) when a tile is missing.
    pub fn read(&self, rows: &[usize], range: Range<u64>, out: &mut [f32]) -> bool {
        let n = (range.end - range.start) as usize;
        let cap = TILE_SAMPLES as usize;
        let mut inner = lock(&self.inner);
        for t in self.tiles_of(&range) {
            let tr = self.tile_range(t);
            let (a, b) = (range.start.max(tr.start), range.end.min(tr.end));
            let ok = self.with_tile(&mut inner, t, |v| {
                for (k, &r) in rows.iter().enumerate() {
                    let src = &v[r * cap + (a - tr.start) as usize..r * cap + (b - tr.start) as usize];
                    out[k * n + (a - range.start) as usize..k * n + (b - range.start) as usize].copy_from_slice(src);
                }
            });
            if ok.is_none() {
                return false;
            }
        }
        true
    }

    /// `[min, max]` of `width` even columns of `range` for rows `rows`, row after row into
    /// `out`: from the buckets when a column spans at least one, else from the samples. Column
    /// edges are moved to bucket edges (by less than one bucket), so no peak is lost. False when a
    /// tile is missing.
    pub fn columns(&self, rows: &[usize], range: Range<u64>, width: usize, out: &mut [[f32; 2]]) -> bool {
        let len = range.end - range.start;
        if width == 0 || len == 0 {
            return true;
        }
        let per = len as f64 / width as f64;
        let edge = |c: usize| range.start + ((c as f64 * per).round() as u64).min(len);
        if per < BUCKET as f64 {
            let n = len as usize;
            let mut samples = vec![0.0f32; rows.len() * n];
            if !self.read(rows, range.clone(), &mut samples) {
                return false;
            }
            for (k, _) in rows.iter().enumerate() {
                for c in 0..width {
                    let (a, b) = ((edge(c) - range.start) as usize, (edge(c + 1) - range.start) as usize);
                    let part = &samples[k * n + a..k * n + b.max(a + 1).min(n)];
                    out[k * width + c] =
                        part.iter().fold([f32::INFINITY, f32::NEG_INFINITY], |m, &v| [m[0].min(v), m[1].max(v)]);
                }
            }
            return true;
        }
        let (cap, buckets) = (TILE_SAMPLES as usize, TILE_SAMPLES as usize / BUCKET);
        let b = BUCKET as u64;
        for o in out.iter_mut().take(rows.len() * width) {
            *o = [f32::INFINITY, f32::NEG_INFINITY];
        }
        // Tile by tile, row by row, in memory order; each bucket goes to the column its start
        // (moved into the range) falls in. One lock for the whole frame
        let mut inner = lock(&self.inner);
        let mut column_of = Vec::with_capacity(buckets);
        for t in self.tiles_of(&range) {
            let first_bucket = t * buckets as u64;
            let (lo, hi) = (range.start / b, range.end.div_ceil(b));
            let (i0, i1) =
                (lo.saturating_sub(first_bucket) as usize, (hi.saturating_sub(first_bucket) as usize).min(buckets));
            if i0 >= i1 {
                continue;
            }
            column_of.clear();
            column_of.extend((i0..i1).map(|i| {
                let start = ((first_bucket + i as u64) * b).max(range.start);
                (((start - range.start) as f64 / per) as usize).min(width - 1)
            }));
            let ok = self.with_tile(&mut inner, t, |v| {
                for (k, &r) in rows.iter().enumerate() {
                    let pairs = &v[self.rows * cap + (r * buckets + i0) * 2..self.rows * cap + (r * buckets + i1) * 2];
                    let row = &mut out[k * width..(k + 1) * width];
                    for (pair, &c) in pairs.chunks_exact(2).zip(&column_of) {
                        let o = &mut row[c];
                        o[0] = o[0].min(pair[0]);
                        o[1] = o[1].max(pair[1]);
                    }
                }
            });
            if ok.is_none() {
                return false;
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tile(rows: usize, n: usize, seed: f32) -> Vec<f32> {
        (0..rows * n).map(|i| ((i as f32) * 0.37 + seed).sin() * 100.0).collect()
    }

    #[test]
    fn tiles_read_back_their_samples_and_columns() {
        let total = TILE_SAMPLES * 2 + 1000;
        let store = TileStore::in_memory(3, total, TILE_MEMORY_BYTES);
        let tiles: Vec<Vec<f32>> = (0..3)
            .map(|t| {
                let r = store.tile_range(t);
                tile(3, (r.end - r.start) as usize, t as f32)
            })
            .collect();
        assert!(!store.covers(&(0..10)));
        for (t, v) in tiles.iter().enumerate() {
            store.put(t as u64, v);
        }
        // Across a tile edge, two of the rows
        let range = TILE_SAMPLES - 100..TILE_SAMPLES + 50;
        assert!(store.covers(&range));
        let mut out = vec![0.0; 2 * 150];
        assert!(store.read(&[2, 0], range.clone(), &mut out));
        let n0 = TILE_SAMPLES as usize;
        assert_eq!(out[0], tiles[0][2 * n0 + n0 - 100]);
        assert_eq!(out[100], tiles[1][2 * n0]);
        assert_eq!(out[150], tiles[0][n0 - 100]);
        // Columns from buckets hold the samples' extremes
        let whole = 0..total;
        let mut cols = vec![[0.0; 2]; 3 * 10];
        assert!(store.columns(&[0, 1, 2], whole.clone(), 10, &mut cols));
        let mut all = vec![0.0; 3 * total as usize];
        assert!(store.read(&[0, 1, 2], whole, &mut all));
        for r in 0..3 {
            let row = &all[r * total as usize..(r + 1) * total as usize];
            let (lo, hi) = row.iter().fold((f32::MAX, f32::MIN), |(a, z), &v| (a.min(v), z.max(v)));
            let cl = cols[r * 10..(r + 1) * 10].iter().map(|c| c[0]).fold(f32::MAX, f32::min);
            let ch = cols[r * 10..(r + 1) * 10].iter().map(|c| c[1]).fold(f32::MIN, f32::max);
            assert_eq!((lo, hi), (cl, ch), "row {r}: every sample in some column");
        }
    }

    #[test]
    fn a_full_store_gives_the_slot_used_longest_ago() {
        let rows = 2;
        let store = TileStore::in_memory(rows, TILE_SAMPLES * 10, 2 * slot_bytes(rows));
        assert_eq!(store.capacity(), 2);
        let n = TILE_SAMPLES as usize;
        store.put(0, &tile(rows, n, 0.0));
        store.put(1, &tile(rows, n, 1.0));
        let mut out = vec![0.0; n];
        assert!(store.read(&[0], store.tile_range(0), &mut out), "tile 0 used again");
        store.put(2, &tile(rows, n, 2.0));
        assert!(store.has(0) && store.has(2) && !store.has(1));
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn a_tile_file_survives_a_reopen_has_one_store_and_another_chain_resets_it() {
        let dir = std::env::current_dir().unwrap().join(format!("target/dspk-tiles-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join("drv/x_drv_main.tiles");
        let (rows, total) = (2, TILE_SAMPLES * 3);
        let v = tile(rows, TILE_SAMPLES as usize, 5.0);
        {
            let store = TileStore::open_file(&path, &[1; 32], rows, total, 64 << 20).unwrap();
            store.put(1, &v);
        }
        let again = TileStore::open_file(&path, &[1; 32], rows, total, 64 << 20).unwrap();
        assert!(again.has(1), "kept on disk");
        let mut out = vec![0.0; TILE_SAMPLES as usize];
        assert!(again.read(&[1], again.tile_range(1), &mut out));
        assert_eq!(out[..], v[TILE_SAMPLES as usize..]);
        // Another store of the same chain while this one lives: refused, its tiles untouched
        let second = TileStore::open_file(&path, &[1; 32], rows, total, 64 << 20);
        assert_eq!(second.err().map(|e| e.kind()), Some(std::io::ErrorKind::WouldBlock));
        assert!(again.has(1));
        drop(again);
        let other = TileStore::open_file(&path, &[2; 32], rows, total, 64 << 20).unwrap();
        assert!(other.is_empty(), "another chain starts empty");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
