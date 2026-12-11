//! A recording's events, one file per events tap: `<tap>.events.bin`.
//!
//! Layout (little-endian): the 8 bytes `DSPKEV01`, a u32 header length, the header (JSON: the
//! tap, the rate its sample indices count in, the record's fields), then one 32-byte record per
//! event: `onset u64, offset u64, peak_sample u64, channel u32, peak_value f32` (an offset of
//! `u64::MAX`: the run ended during the event). numpy reads the
//! records in one call (`np.fromfile(f, dtype, offset=12 + header_len)`); about 15× smaller than
//! a JSON line each.

use std::fs::File;
use std::io::{BufWriter, Read as _, Write as _};
use std::path::Path;

use dspk_ops::crossings::CrossingEvent;
use serde_json::json;

/// The file's first bytes.
pub const MAGIC: &[u8; 8] = b"DSPKEV01";
/// One event's bytes.
pub const RECORD_BYTES: usize = 32;

/// One event as stored.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StoredEvent {
    pub onset: u64,
    pub offset: u64,
    pub peak_sample: u64,
    pub channel: u32,
    pub peak_value: f32,
}

impl From<&CrossingEvent> for StoredEvent {
    fn from(e: &CrossingEvent) -> Self {
        Self {
            onset: e.onset,
            offset: e.offset.unwrap_or(u64::MAX),
            peak_sample: e.peak_sample,
            channel: e.channel as u32,
            peak_value: e.peak_value,
        }
    }
}

/// Appends events to a tap's file.
pub struct EventsWriter {
    file: BufWriter<File>,
}

impl EventsWriter {
    /// A new file at `path` for `tap`, its samples counted at `rate_hz`.
    pub fn create(path: &Path, tap: &str, rate_hz: f64) -> std::io::Result<Self> {
        let mut file = BufWriter::new(File::create(path)?);
        let header = json!({
            "tap": tap,
            "rate_hz": rate_hz,
            "fields": ["onset:u64", "offset:u64", "peak_sample:u64", "channel:u32", "peak_value:f32"],
        })
        .to_string();
        file.write_all(MAGIC)?;
        file.write_all(&(header.len() as u32).to_le_bytes())?;
        file.write_all(header.as_bytes())?;
        Ok(Self { file })
    }

    /// Appends `events`.
    pub fn push(&mut self, events: &[CrossingEvent]) -> std::io::Result<()> {
        let mut buf = Vec::with_capacity(events.len() * RECORD_BYTES);
        for e in events {
            let e = StoredEvent::from(e);
            buf.extend_from_slice(&e.onset.to_le_bytes());
            buf.extend_from_slice(&e.offset.to_le_bytes());
            buf.extend_from_slice(&e.peak_sample.to_le_bytes());
            buf.extend_from_slice(&e.channel.to_le_bytes());
            buf.extend_from_slice(&e.peak_value.to_le_bytes());
        }
        self.file.write_all(&buf)
    }

    /// Writes what is buffered.
    pub fn flush(&mut self) -> std::io::Result<()> {
        self.file.flush()
    }
}

/// Reads a tap's file: its header (JSON) and its events.
pub fn read(path: &Path) -> std::io::Result<(serde_json::Value, Vec<StoredEvent>)> {
    let mut bytes = Vec::new();
    File::open(path)?.read_to_end(&mut bytes)?;
    let bad = |what: &str| std::io::Error::new(std::io::ErrorKind::InvalidData, format!("{}: {what}", path.display()));
    if bytes.len() < 12 || &bytes[..8] != MAGIC {
        return Err(bad("not a dspk events file"));
    }
    let len = u32::from_le_bytes(bytes[8..12].try_into().expect("4 bytes")) as usize;
    let body = 12 + len;
    if bytes.len() < body {
        return Err(bad("its header is cut"));
    }
    let header = serde_json::from_slice(&bytes[12..body]).map_err(|e| bad(&e.to_string()))?;
    let u64_at = |r: &[u8], at: usize| u64::from_le_bytes(r[at..at + 8].try_into().expect("8 bytes"));
    let events = bytes[body..]
        .chunks_exact(RECORD_BYTES)
        .map(|r| StoredEvent {
            onset: u64_at(r, 0),
            offset: u64_at(r, 8),
            peak_sample: u64_at(r, 16),
            channel: u32::from_le_bytes(r[24..28].try_into().expect("4 bytes")),
            peak_value: f32::from_le_bytes(r[28..32].try_into().expect("4 bytes")),
        })
        .collect();
    Ok((header, events))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn events_round_trip_with_their_header() {
        let dir = std::env::temp_dir().join(format!("dspk-events-file-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("spikes.events.bin");
        let e = |onset: u64, channel: usize| CrossingEvent {
            channel,
            onset,
            offset: Some(onset + 5),
            peak_sample: onset + 2,
            peak_value: -91.5,
        };
        let mut w = EventsWriter::create(&path, "spikes", 30_000.0).unwrap();
        w.push(&[e(100, 3), e(250, 17)]).unwrap();
        w.push(&[]).unwrap();
        w.flush().unwrap();
        drop(w);
        let (header, events) = read(&path).unwrap();
        assert_eq!(header["tap"], "spikes");
        assert_eq!(header["rate_hz"], 30_000.0);
        assert_eq!(events.len(), 2);
        assert_eq!(
            events[1],
            StoredEvent { onset: 250, offset: 255, peak_sample: 252, channel: 17, peak_value: -91.5 }
        );
        let size = std::fs::metadata(&path).unwrap().len() as usize;
        assert_eq!((size - 12 - header.to_string().len()) % RECORD_BYTES, 0);
        std::fs::remove_dir_all(&dir).ok();
    }
}
