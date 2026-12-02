//! The processed windows curation reads, kept on disk beside a derived chain's pyramid
//! (`drv/<drv>_drv_<source>.windows`): reopening reads them instead of computing. One file per
//! chain, written whole; another recording, chain or set of windows replaces it.
//!
//! Layout (little-endian): magic, key length and key, channels, samples per window, count, the
//! starts (`u64`), then every window's float32 values, channel-major.

use std::io::{Read, Write};
use std::path::PathBuf;

use dspk_ops::base::{DspError, DspResult};

const MAGIC: &[u8; 8] = b"DSPKWIN1";

/// Where a chain's windows are kept, and what they were made from.
pub struct WindowsFile {
    path: PathBuf,
    key: String,
}

impl WindowsFile {
    /// The file at `path`, valid for `key` (the recording's identity and the chain's signature).
    pub fn new(path: PathBuf, key: String) -> Self {
        Self { path, key }
    }

    fn header(&self, channels: usize, len: u64, starts: &[u64]) -> Vec<u8> {
        let mut h = MAGIC.to_vec();
        h.extend((self.key.len() as u64).to_le_bytes());
        h.extend(self.key.as_bytes());
        for v in [channels as u64, len, starts.len() as u64].iter().chain(starts) {
            h.extend(v.to_le_bytes());
        }
        h
    }

    /// The kept windows, when the file holds exactly these.
    pub fn load(&self, channels: usize, len: u64, starts: &[u64]) -> Option<Vec<Vec<f32>>> {
        let expected = self.header(channels, len, starts);
        let values = channels * len as usize;
        let mut file = std::fs::File::open(&self.path).ok()?;
        let size = (expected.len() + starts.len() * values * 4) as u64;
        if file.metadata().ok()?.len() != size {
            return None;
        }
        let mut header = vec![0u8; expected.len()];
        file.read_exact(&mut header).ok()?;
        if header != expected {
            return None;
        }
        let mut bytes = vec![0u8; values * 4];
        let mut out = Vec::with_capacity(starts.len());
        for _ in starts {
            file.read_exact(&mut bytes).ok()?;
            out.push(bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect());
        }
        Some(out)
    }

    /// Keeps `windows`, replacing what was there only once they are written whole.
    pub fn save(&self, channels: usize, len: u64, starts: &[u64], windows: &[Vec<f32>]) -> DspResult<()> {
        let fail = |e: std::io::Error| DspError::Io(format!("{}: {e}", self.path.display()));
        if windows.len() != starts.len() || windows.iter().any(|w| w.len() != channels * len as usize) {
            return Err(DspError::InvalidConfig("windows of another shape than their header".into()));
        }
        if let Some(dir) = self.path.parent() {
            std::fs::create_dir_all(dir).map_err(fail)?;
        }
        // Named by process: two apps on one recording do not write one file
        let part = self.path.with_extension(format!("windows.{}.part", std::process::id()));
        let written = (|| {
            let mut file = std::io::BufWriter::new(std::fs::File::create(&part)?);
            file.write_all(&self.header(channels, len, starts))?;
            for v in windows.iter().flatten() {
                file.write_all(&v.to_le_bytes())?;
            }
            file.flush()?;
            std::fs::rename(&part, &self.path)
        })();
        if written.is_err() {
            let _ = std::fs::remove_file(&part);
        }
        written.map_err(fail)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windows_come_back_only_for_the_same_key_and_shape() {
        let dir = std::env::temp_dir().join(format!("dspk-windows-{}", std::process::id()));
        let path = dir.join("a.windows");
        let file = WindowsFile::new(path.clone(), "chain 1".into());
        let windows = vec![vec![1.0f32, -2.5, 3.0, 4.0], vec![5.0, 6.0, f32::MIN, 8.0]];
        assert!(file.load(2, 2, &[0, 10]).is_none());
        file.save(2, 2, &[0, 10], &windows).unwrap();
        assert_eq!(file.load(2, 2, &[0, 10]), Some(windows.clone()));
        assert!(file.load(2, 2, &[0, 11]).is_none(), "other windows");
        assert!(WindowsFile::new(path.clone(), "chain 2".into()).load(2, 2, &[0, 10]).is_none(), "another chain");
        std::fs::write(&path, b"short").unwrap();
        assert!(file.load(2, 2, &[0, 10]).is_none(), "a damaged file");
        assert!(file.save(2, 2, &[0], &windows).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
