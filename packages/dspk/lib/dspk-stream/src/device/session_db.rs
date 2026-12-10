//! Embedded Turso (`session.db`) for live device and rig-coordinator metadata.
//!
//! Stores lifecycle events, Git-like pipeline revisions, user/stimulus markers, master clock sync
//! samples, 1-second `timeline_bins` (for instant morning-reconnect Timeline overview without
//! scanning gigabytes of raw waveforms), and crash-safe `video_frames` byte-offset seek indices.
//! Uses standard SQLite file format via the pure-Rust `turso` engine (async + `io_uring` on Linux).

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use turso::{Builder, Connection, Database};

use crate::live::wire;

/// One 1-second summary bin stored in `timeline_bins` for fast morning catch-up.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TimelineBinRow {
    pub device: String,
    pub bin_idx: u64,
    pub start_sample: u64,
    pub end_sample: u64,
    pub min_val: f32,
    pub max_val: f32,
    pub rms: f32,
    pub dropped: u64,
}

impl From<TimelineBinRow> for wire::TimelineBin {
    fn from(r: TimelineBinRow) -> Self {
        Self {
            device: r.device,
            bin_idx: r.bin_idx,
            start_sample: r.start_sample,
            end_sample: r.end_sample,
            min_val: r.min_val,
            max_val: r.max_val,
            rms: r.rms,
            dropped: r.dropped,
        }
    }
}

/// One indexed video frame stored in `video_frames` for O(1) crash-safe seeking.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VideoFrameIndexRow {
    pub device: String,
    pub frame_idx: u64,
    pub pts_ns: u64,
    pub byte_offset: u64,
    pub byte_len: u32,
    pub is_keyframe: bool,
}

/// One clock comparison stored in `clock_sync`: `peer`'s measurement of `device`'s clock (device
/// minus peer, ns), its round trip, and the rate between the two (ppm; device faster: positive).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClockSyncRow {
    pub unix_ns: u64,
    pub device: String,
    pub peer: String,
    pub offset_ns: i64,
    pub rtt_ns: u64,
    pub rate_ppm: f64,
}

/// One event row stored in `events`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionEventRow {
    pub unix_ns: u64,
    pub sample: u64,
    pub device: String,
    pub level: String,
    pub kind: String,
    pub payload_json: String,
}

/// Async embedded Turso session database (`session.db`).
pub struct TursoSessionDb {
    path: PathBuf,
    _db: Database,
    conn: Connection,
}

impl TursoSessionDb {
    /// Opens (or creates) `path` and ensures all live session tables & indexes exist.
    pub async fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).with_context(|| format!("create {}", parent.display()))?;
        }
        let path_str = path.to_str().context("session.db path must be valid UTF-8")?;
        let db = Builder::new_local(path_str)
            .build()
            .await
            .with_context(|| format!("open Turso session DB at {}", path.display()))?;
        let conn = db.connect().context("connect to Turso session DB")?;
        let this = Self { path, _db: db, conn };
        this.init_schema().await?;
        Ok(this)
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    async fn init_schema(&self) -> Result<()> {
        let statements = [
            "CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                unix_ns INTEGER NOT NULL,
                sample INTEGER NOT NULL,
                device TEXT NOT NULL,
                level TEXT NOT NULL,
                kind TEXT NOT NULL,
                payload_json TEXT NOT NULL
            )",
            "CREATE INDEX IF NOT EXISTS idx_events_sample ON events (device, sample)",
            "CREATE TABLE IF NOT EXISTS revisions (
                rev_id TEXT PRIMARY KEY,
                parent_rev TEXT,
                effective_sample INTEGER NOT NULL,
                unix_ns INTEGER NOT NULL,
                device TEXT NOT NULL,
                spec_json TEXT NOT NULL
            )",
            "CREATE TABLE IF NOT EXISTS markers (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                unix_ns INTEGER NOT NULL,
                sample INTEGER NOT NULL,
                device TEXT NOT NULL,
                label TEXT NOT NULL
            )",
            "CREATE TABLE IF NOT EXISTS clock_sync (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                unix_ns INTEGER NOT NULL,
                device TEXT NOT NULL,
                peer TEXT NOT NULL,
                offset_ns INTEGER NOT NULL,
                rtt_ns INTEGER NOT NULL,
                rate_ppm REAL NOT NULL
            )",
            "CREATE TABLE IF NOT EXISTS timeline_bins (
                device TEXT NOT NULL,
                bin_idx INTEGER NOT NULL,
                start_sample INTEGER NOT NULL,
                end_sample INTEGER NOT NULL,
                min_val REAL NOT NULL,
                max_val REAL NOT NULL,
                rms REAL NOT NULL,
                dropped INTEGER NOT NULL,
                PRIMARY KEY (device, bin_idx)
            )",
            "CREATE TABLE IF NOT EXISTS video_frames (
                device TEXT NOT NULL,
                frame_idx INTEGER NOT NULL,
                pts_ns INTEGER NOT NULL,
                byte_offset INTEGER NOT NULL,
                byte_len INTEGER NOT NULL,
                is_keyframe INTEGER NOT NULL,
                PRIMARY KEY (device, frame_idx)
            )",
            "CREATE INDEX IF NOT EXISTS idx_video_device_pts ON video_frames (device, pts_ns)",
        ];
        for sql in statements {
            self.conn.execute(sql, ()).await.with_context(|| format!("schema DDL failed: {sql}"))?;
        }
        Ok(())
    }

    pub async fn insert_event(&self, row: &SessionEventRow) -> Result<()> {
        self.conn
            .execute(
                "INSERT INTO events (unix_ns, sample, device, level, kind, payload_json) VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                (
                    row.unix_ns as i64,
                    row.sample as i64,
                    row.device.as_str(),
                    row.level.as_str(),
                    row.kind.as_str(),
                    row.payload_json.as_str(),
                ),
            )
            .await?;
        Ok(())
    }

    pub async fn insert_revision(
        &self,
        rev_id: &str,
        parent_rev: Option<&str>,
        effective_sample: u64,
        unix_ns: u64,
        device: &str,
        spec_json: &str,
    ) -> Result<()> {
        self.conn
            .execute(
                "INSERT OR REPLACE INTO revisions (rev_id, parent_rev, effective_sample, unix_ns, device, spec_json)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                (rev_id, parent_rev.unwrap_or(""), effective_sample as i64, unix_ns as i64, device, spec_json),
            )
            .await?;
        Ok(())
    }

    pub async fn insert_marker(&self, unix_ns: u64, sample: u64, device: &str, label: &str) -> Result<()> {
        self.conn
            .execute(
                "INSERT INTO markers (unix_ns, sample, device, label) VALUES (?1, ?2, ?3, ?4)",
                (unix_ns as i64, sample as i64, device, label),
            )
            .await?;
        Ok(())
    }

    /// One clock comparison ([`ClockSyncRow`]).
    pub async fn insert_clock_sync(&self, row: &ClockSyncRow) -> Result<()> {
        self.conn
            .execute(
                "INSERT INTO clock_sync (unix_ns, device, peer, offset_ns, rtt_ns, rate_ppm) VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                (
                    row.unix_ns as i64,
                    row.device.as_str(),
                    row.peer.as_str(),
                    row.offset_ns,
                    row.rtt_ns as i64,
                    row.rate_ppm,
                ),
            )
            .await?;
        Ok(())
    }

    /// The revisions of `device`, oldest first: (rev_id, parent, effective sample, spec).
    pub async fn query_revisions(&self, device: &str) -> Result<Vec<(String, String, u64, String)>> {
        let mut rows = self
            .conn
            .query(
                "SELECT rev_id, parent_rev, effective_sample, spec_json FROM revisions WHERE device = ?1 ORDER BY unix_ns",
                (device,),
            )
            .await?;
        let mut out = Vec::new();
        while let Some(row) = rows.next().await? {
            out.push((row.get(0)?, row.get(1)?, row.get::<i64>(2)?.max(0) as u64, row.get(3)?));
        }
        Ok(out)
    }

    /// The events of `device` of `kind` (every kind when empty), oldest first.
    pub async fn query_events(&self, device: &str, kind: &str) -> Result<Vec<SessionEventRow>> {
        let mut rows = self
            .conn
            .query(
                "SELECT unix_ns, sample, device, level, kind, payload_json FROM events
                 WHERE device = ?1 AND (?2 = '' OR kind = ?2) ORDER BY id",
                (device, kind),
            )
            .await?;
        let mut out = Vec::new();
        while let Some(row) = rows.next().await? {
            out.push(SessionEventRow {
                unix_ns: row.get::<i64>(0)?.max(0) as u64,
                sample: row.get::<i64>(1)?.max(0) as u64,
                device: row.get(2)?,
                level: row.get(3)?,
                kind: row.get(4)?,
                payload_json: row.get(5)?,
            });
        }
        Ok(out)
    }

    /// The clock rows of `device`, oldest first.
    pub async fn query_clock(&self, device: &str) -> Result<Vec<ClockSyncRow>> {
        let mut rows = self
            .conn
            .query(
                "SELECT unix_ns, device, peer, offset_ns, rtt_ns, rate_ppm FROM clock_sync WHERE device = ?1 ORDER BY id",
                (device,),
            )
            .await?;
        let mut out = Vec::new();
        while let Some(row) = rows.next().await? {
            out.push(ClockSyncRow {
                unix_ns: row.get::<i64>(0)?.max(0) as u64,
                device: row.get(1)?,
                peer: row.get(2)?,
                offset_ns: row.get(3)?,
                rtt_ns: row.get::<i64>(4)?.max(0) as u64,
                rate_ppm: row.get(5)?,
            });
        }
        Ok(out)
    }

    pub async fn insert_timeline_bin(&self, bin: &TimelineBinRow) -> Result<()> {
        self.conn
            .execute(
                "INSERT OR REPLACE INTO timeline_bins
                 (device, bin_idx, start_sample, end_sample, min_val, max_val, rms, dropped)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
                (
                    bin.device.as_str(),
                    bin.bin_idx as i64,
                    bin.start_sample as i64,
                    bin.end_sample as i64,
                    f64::from(bin.min_val),
                    f64::from(bin.max_val),
                    f64::from(bin.rms),
                    bin.dropped as i64,
                ),
            )
            .await?;
        Ok(())
    }

    pub async fn insert_video_frame(&self, row: &VideoFrameIndexRow) -> Result<()> {
        self.conn
            .execute(
                "INSERT OR REPLACE INTO video_frames
                 (device, frame_idx, pts_ns, byte_offset, byte_len, is_keyframe)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                (
                    row.device.as_str(),
                    row.frame_idx as i64,
                    row.pts_ns as i64,
                    row.byte_offset as i64,
                    i64::from(row.byte_len),
                    if row.is_keyframe { 1i64 } else { 0i64 },
                ),
            )
            .await?;
        Ok(())
    }

    /// Queries timeline summary bins (optionally filtered by `device`, downsampled to at most
    /// `max_bins` if `max_bins > 0`) for instant morning-reconnect Timeline display.
    pub async fn query_timeline_bins(&self, device: &str, max_bins: usize) -> Result<Vec<TimelineBinRow>> {
        let mut rows = if device.is_empty() {
            self.conn
                .query(
                    "SELECT device, bin_idx, start_sample, end_sample, min_val, max_val, rms, dropped
                     FROM timeline_bins ORDER BY device, bin_idx ASC",
                    (),
                )
                .await?
        } else {
            self.conn
                .query(
                    "SELECT device, bin_idx, start_sample, end_sample, min_val, max_val, rms, dropped
                     FROM timeline_bins WHERE device = ?1 ORDER BY bin_idx ASC",
                    [device],
                )
                .await?
        };

        let mut all = Vec::new();
        while let Some(row) = rows.next().await? {
            let dev: String = row.get(0)?;
            let bin_idx: i64 = row.get(1)?;
            let start_sample: i64 = row.get(2)?;
            let end_sample: i64 = row.get(3)?;
            let min_val: f64 = row.get(4)?;
            let max_val: f64 = row.get(5)?;
            let rms: f64 = row.get(6)?;
            let dropped: i64 = row.get(7)?;
            all.push(TimelineBinRow {
                device: dev,
                bin_idx: bin_idx.max(0) as u64,
                start_sample: start_sample.max(0) as u64,
                end_sample: end_sample.max(0) as u64,
                min_val: min_val as f32,
                max_val: max_val as f32,
                rms: rms as f32,
                dropped: dropped.max(0) as u64,
            });
        }

        if max_bins == 0 || all.len() <= max_bins {
            return Ok(all);
        }
        // Coalesce adjacent bins to keep payload bounded for multi-hour recordings.
        let group = all.len().div_ceil(max_bins);
        let mut reduced = Vec::with_capacity(max_bins);
        for chunk in all.chunks(group) {
            let first = &chunk[0];
            let last = &chunk[chunk.len() - 1];
            let min_val = chunk.iter().map(|b| b.min_val).fold(f32::INFINITY, f32::min);
            let max_val = chunk.iter().map(|b| b.max_val).fold(f32::NEG_INFINITY, f32::max);
            let rms = (chunk.iter().map(|b| b.rms * b.rms).sum::<f32>() / chunk.len() as f32).sqrt();
            let dropped = chunk.iter().map(|b| b.dropped).sum();
            reduced.push(TimelineBinRow {
                device: first.device.clone(),
                bin_idx: first.bin_idx,
                start_sample: first.start_sample,
                end_sample: last.end_sample,
                min_val,
                max_val,
                rms,
                dropped,
            });
        }
        Ok(reduced)
    }

    /// Queries the nearest keyframe at or before `pts_ns` for O(1) video seek.
    pub async fn query_keyframe_at(&self, device: &str, pts_ns: u64) -> Result<Option<VideoFrameIndexRow>> {
        let mut rows = self
            .conn
            .query(
                "SELECT device, frame_idx, pts_ns, byte_offset, byte_len, is_keyframe
                 FROM video_frames
                 WHERE device = ?1 AND is_keyframe = 1 AND pts_ns <= ?2
                 ORDER BY pts_ns DESC LIMIT 1",
                (device, pts_ns as i64),
            )
            .await?;
        let Some(row) = rows.next().await? else { return Ok(None) };
        Ok(Some(VideoFrameIndexRow {
            device: row.get(0)?,
            frame_idx: row.get::<i64>(1)?.max(0) as u64,
            pts_ns: row.get::<i64>(2)?.max(0) as u64,
            byte_offset: row.get::<i64>(3)?.max(0) as u64,
            byte_len: row.get::<i64>(4)?.max(0) as u32,
            is_keyframe: row.get::<i64>(5)? != 0,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn turso_session_db_timeline_and_video_index() {
        let dir = std::env::temp_dir().join(format!("dspk_turso_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let db = TursoSessionDb::open(dir.join("session.db")).await.unwrap();

        db.insert_event(&SessionEventRow {
            unix_ns: 1_000,
            sample: 0,
            device: "ephys-01".into(),
            level: "info".into(),
            kind: "start".into(),
            payload_json: r#"{"channels":385}"#.into(),
        })
        .await
        .unwrap();

        for i in 0..20u64 {
            db.insert_timeline_bin(&TimelineBinRow {
                device: "ephys-01".into(),
                bin_idx: i,
                start_sample: i * 30_000,
                end_sample: (i + 1) * 30_000,
                min_val: -100.0 - i as f32,
                max_val: 100.0 + i as f32,
                rms: 25.0,
                dropped: 0,
            })
            .await
            .unwrap();
        }

        let all = db.query_timeline_bins("ephys-01", 0).await.unwrap();
        assert_eq!(all.len(), 20);
        let reduced = db.query_timeline_bins("ephys-01", 5).await.unwrap();
        assert_eq!(reduced.len(), 5);
        assert_eq!(reduced[0].start_sample, 0);
        assert_eq!(reduced[4].end_sample, 20 * 30_000);

        db.insert_video_frame(&VideoFrameIndexRow {
            device: "video-01".into(),
            frame_idx: 0,
            pts_ns: 0,
            byte_offset: 0,
            byte_len: 12_345,
            is_keyframe: true,
        })
        .await
        .unwrap();
        db.insert_video_frame(&VideoFrameIndexRow {
            device: "video-01".into(),
            frame_idx: 120,
            pts_ns: 1_000_000_000,
            byte_offset: 400_000,
            byte_len: 14_000,
            is_keyframe: true,
        })
        .await
        .unwrap();

        let kf = db.query_keyframe_at("video-01", 1_500_000_000).await.unwrap().unwrap();
        assert_eq!(kf.frame_idx, 120);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
