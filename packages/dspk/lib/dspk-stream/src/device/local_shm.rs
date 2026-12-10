//! Taps for programs on the same machine (`[local] shm = true`): every block of every tap also
//! goes to a shared-memory ring (kitchen-stream's `shm`), `/dev/shm/dspk-<device>-<tap>`, so a
//! recorder or a sorter next to the device reads it without the network stack. The frames are the
//! network's (the same bytes as a full subscription: every channel), numbered per ring.
//!
//! A ring is made with a tap's first frame, its slots four times that frame (at least 64 KiB). A
//! later frame too large for them (a video keyframe much larger than the first frame) makes the
//! ring again, twice as large: a reader sees its ring replaced (`dspk device read-shm` opens it
//! again).

use std::collections::HashMap;

use kitchen_stream::Frame;
use kitchen_stream::shm::{ShmError, Writer, path_for};

use crate::device::config::LocalConfig;

/// The smallest slot of a ring (bytes).
const MIN_SLOT: usize = 64 << 10;

/// The device's rings, by tap.
pub struct LocalRings {
    device: String,
    slots: usize,
    rings: HashMap<String, Writer>,
}

impl LocalRings {
    pub fn new(device: &str, slots: usize) -> Self {
        Self { device: device.into(), slots: slots.max(2), rings: HashMap::new() }
    }

    /// Drops the rings of taps that are gone (their files go with them).
    pub fn keep_only(&mut self, taps: &[String]) {
        self.rings.retain(|t, _| taps.contains(t));
    }

    /// Writes `frame` to `tap`'s ring, making it first (or again, larger) when needed.
    pub fn write(&mut self, tap: &str, mut frame: Frame) {
        let needed = kitchen_stream::datagram::HEADER_BYTES + frame.data.len();
        let slot = match self.rings.get(tap) {
            Some(w) if needed <= w.max_data() + kitchen_stream::datagram::HEADER_BYTES => None,
            Some(w) => Some(((w.max_data() + kitchen_stream::datagram::HEADER_BYTES) * 2).max(needed * 2)),
            None => Some((needed * 4).max(MIN_SLOT)),
        };
        if let Some(slot_bytes) = slot {
            let path = path_for(&LocalConfig::ring_name(&self.device, tap));
            self.rings.remove(tap);
            match Writer::create(&path, self.slots, slot_bytes) {
                Ok(w) => {
                    tracing::info!(
                        "tap {tap}: shared memory at {} ({} × {} B)",
                        path.display(),
                        self.slots,
                        slot_bytes
                    );
                    self.rings.insert(tap.into(), w);
                }
                Err(e) => {
                    tracing::warn!("tap {tap}: no shared memory: {e}");
                    return;
                }
            }
        }
        let Some(w) = self.rings.get_mut(tap) else { return };
        frame.sequence = w.written();
        if let Err(e @ ShmError::TooLarge { .. }) = w.write(&frame) {
            tracing::warn!("tap {tap}: {e}");
        }
    }
}
