//! The device's own session database (`<data>/session.db`, turso): everything the device does,
//! in Preview as in Recording, kept next to its recordings so the device stays self-contained
//! (no coordinator needed). Every line of its session log (logs, clients, control, lifecycle,
//! parameters, closed-loop firings), every pipeline revision with its spec and the sample it
//! applies from, every mark, and every client's clock comparison (offset and rate).
//!
//! Writing never holds the device up: rows go through a channel to a thread of its own, which
//! writes them in order. A failed write is logged and the next one tried.

use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::thread::JoinHandle;

use crate::device::revisions::PipelineRevision;
use crate::device::session_db::{ClockSyncRow, SessionEventRow, TursoSessionDb};

/// One row for the session database.
enum Row {
    Event(SessionEventRow),
    Revision {
        rev_id: String,
        parent: Option<String>,
        effective_sample: u64,
        unix_ns: u64,
        spec_json: String,
    },
    Marker {
        unix_ns: u64,
        sample: u64,
        label: String,
    },
    Clock(ClockSyncRow),
    /// Answers once every row sent before it is written (tests, shutting down).
    Flush(mpsc::Sender<()>),
    /// Reads back (after every row sent before): events of a kind ("" every kind), revisions,
    /// clock rows.
    Events(String, mpsc::Sender<Vec<SessionEventRow>>),
    Revisions(mpsc::Sender<Vec<StoredRevision>>),
    ClockRead(mpsc::Sender<Vec<ClockSyncRow>>),
}

/// A revision as stored: its id, parent ("" for the first), the sample it applies from, its spec.
#[derive(Debug, Clone, PartialEq)]
pub struct StoredRevision {
    pub rev_id: String,
    pub parent: String,
    pub effective_sample: u64,
    pub spec_json: String,
}

/// The device's session database, written on a thread of its own.
pub struct SessionStore {
    device: String,
    path: PathBuf,
    rows: Option<mpsc::Sender<Row>>,
    thread: Option<JoinHandle<()>>,
}

impl SessionStore {
    /// Opens (or creates) the database at `path` for `device`; fails when it cannot be opened.
    pub fn open(path: impl AsRef<Path>, device: impl Into<String>) -> anyhow::Result<Self> {
        let (path, device) = (path.as_ref().to_path_buf(), device.into());
        let (tx, rx) = mpsc::channel::<Row>();
        let (opened_tx, opened_rx) = mpsc::channel::<anyhow::Result<()>>();
        let (p, d) = (path.clone(), device.clone());
        let thread = std::thread::Builder::new().name("session db".into()).spawn(move || {
            let runtime = match tokio::runtime::Builder::new_current_thread().enable_all().build() {
                Ok(r) => r,
                Err(e) => {
                    let _ = opened_tx.send(Err(e.into()));
                    return;
                }
            };
            runtime.block_on(async move {
                let db = match TursoSessionDb::open(&p).await {
                    Ok(db) => {
                        let _ = opened_tx.send(Ok(()));
                        db
                    }
                    Err(e) => {
                        let _ = opened_tx.send(Err(e));
                        return;
                    }
                };
                while let Ok(row) = rx.recv() {
                    let written = match row {
                        Row::Event(e) => db.insert_event(&e).await,
                        Row::Revision { rev_id, parent, effective_sample, unix_ns, spec_json } => {
                            db.insert_revision(&rev_id, parent.as_deref(), effective_sample, unix_ns, &d, &spec_json)
                                .await
                        }
                        Row::Marker { unix_ns, sample, label } => db.insert_marker(unix_ns, sample, &d, &label).await,
                        Row::Clock(c) => db.insert_clock_sync(&c).await,
                        Row::Flush(done) => {
                            let _ = done.send(());
                            Ok(())
                        }
                        Row::Events(kind, back) => db.query_events(&d, &kind).await.map(|r| {
                            let _ = back.send(r);
                        }),
                        Row::Revisions(back) => db.query_revisions(&d).await.map(|r| {
                            let _ = back.send(
                                r.into_iter()
                                    .map(|(rev_id, parent, effective_sample, spec_json)| StoredRevision {
                                        rev_id,
                                        parent,
                                        effective_sample,
                                        spec_json,
                                    })
                                    .collect(),
                            );
                        }),
                        Row::ClockRead(back) => db.query_clock(&d).await.map(|r| {
                            let _ = back.send(r);
                        }),
                    };
                    if let Err(e) = written {
                        tracing::warn!("session db {}: {e:#}", p.display());
                    }
                }
            });
        })?;
        opened_rx.recv().map_err(|_| anyhow::anyhow!("the session db thread stopped"))??;
        Ok(Self { device, path, rows: Some(tx), thread: Some(thread) })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    fn send(&self, row: Row) {
        if let Some(rows) = &self.rows {
            let _ = rows.send(row);
        }
    }

    /// A line of the session log: `kind` and its fields, at `sample` of the run (0 outside one).
    pub fn event(&self, unix_ns: u64, sample: u64, level: &str, kind: &str, payload: &serde_json::Value) {
        self.send(Row::Event(SessionEventRow {
            unix_ns,
            sample,
            device: self.device.clone(),
            level: level.into(),
            kind: kind.into(),
            payload_json: payload.to_string(),
        }));
    }

    /// A pipeline revision: its id, parent, the sample it applies from, and the spec.
    pub fn revision(&self, rev: &PipelineRevision, spec_json: &str) {
        self.send(Row::Revision {
            rev_id: rev.rev_id.clone(),
            parent: rev.parent_rev.clone(),
            effective_sample: rev.effective_sample,
            unix_ns: rev.unix_ns,
            spec_json: spec_json.into(),
        });
    }

    pub fn marker(&self, unix_ns: u64, sample: u64, label: &str) {
        self.send(Row::Marker { unix_ns, sample, label: label.into() });
    }

    /// `peer`'s clock comparison with this device.
    pub fn clock(&self, unix_ns: u64, peer: &str, offset_ns: i64, rtt_ns: u64, rate_ppm: f64) {
        self.send(Row::Clock(ClockSyncRow {
            unix_ns,
            device: self.device.clone(),
            peer: peer.into(),
            offset_ns,
            rtt_ns,
            rate_ppm,
        }));
    }

    /// The session's lines of `kind` ("" every kind), oldest first.
    pub fn events(&self, kind: &str) -> Vec<SessionEventRow> {
        let (tx, rx) = mpsc::channel();
        self.send(Row::Events(kind.into(), tx));
        rx.recv().unwrap_or_default()
    }

    /// The pipeline revisions, oldest first.
    pub fn revisions(&self) -> Vec<StoredRevision> {
        let (tx, rx) = mpsc::channel();
        self.send(Row::Revisions(tx));
        rx.recv().unwrap_or_default()
    }

    /// The clients' clock comparisons, oldest first.
    pub fn clock_rows(&self) -> Vec<ClockSyncRow> {
        let (tx, rx) = mpsc::channel();
        self.send(Row::ClockRead(tx));
        rx.recv().unwrap_or_default()
    }

    /// Waits until every row sent so far is written.
    pub fn flush(&self) {
        let (tx, rx) = mpsc::channel();
        self.send(Row::Flush(tx));
        let _ = rx.recv();
    }
}

impl Drop for SessionStore {
    fn drop(&mut self) {
        // Closing the channel ends the thread once it wrote what was sent
        self.rows.take();
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}
