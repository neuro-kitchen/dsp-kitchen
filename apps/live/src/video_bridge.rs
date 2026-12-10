//! Live video bridge between incoming QUIC `TAP_KIND_VIDEO` frames and `kitchen_views::FrameView`.
//!
//! Runs H.264 Annex-B decoding (`openh264`) on a dedicated background thread so the GPUI UI thread
//! never blocks. Decoded RGBA frames are kept in a bounded rolling ring buffer wrapped by
//! [`LiveVideoSource`], which implements [`kitchen_views::video::VideoSource`] so
//! `kitchen_views::FrameView` / `VideoView` renders live frames natively on the workspace [`Clock`].

use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use kitchen_views::video::{Frame, FrameTimes, VideoError, VideoInfo, VideoResult, VideoSource};
use openh264::decoder::Decoder;
use openh264::formats::YUVSource as _;
use tokio::sync::mpsc;

/// Bounded rolling ring of decoded RGBA frames for live display and short rewind.
pub struct LiveVideoRing {
    capacity: usize,
    width: u32,
    height: u32,
    frames: VecDeque<Frame>,
    pub latest_index: usize,
    pub latest_time_sec: f64,
    pub decoded_count: u64,
    pub dropped_count: u64,
}

impl LiveVideoRing {
    pub fn new(width: u32, height: u32, capacity: usize) -> Self {
        Self {
            capacity: capacity.max(8),
            width: width.max(16),
            height: height.max(16),
            frames: VecDeque::with_capacity(capacity.max(8)),
            latest_index: 0,
            latest_time_sec: 0.0,
            decoded_count: 0,
            dropped_count: 0,
        }
    }

    pub fn push(&mut self, frame: Frame) {
        self.width = frame.width;
        self.height = frame.height;
        self.latest_index = frame.index;
        self.latest_time_sec = frame.time;
        self.decoded_count += 1;
        if self.frames.len() >= self.capacity {
            self.frames.pop_front();
        }
        self.frames.push_back(frame);
    }

    pub fn get_or_latest(&self, index: usize) -> Option<Frame> {
        self.frames
            .iter()
            .rev()
            .find(|f| f.index <= index)
            .or_else(|| self.frames.back())
            .cloned()
    }
}

/// [`VideoSource`] backed by [`LiveVideoRing`] so `kitchen_views::FrameView` renders live frames.
pub struct LiveVideoSource {
    info: VideoInfo,
    ring: Arc<Mutex<LiveVideoRing>>,
}

impl LiveVideoSource {
    pub fn new(ring: Arc<Mutex<LiveVideoRing>>, width: u32, height: u32, fps: f64) -> Self {
        // Pre-populate a nominal time axis (e.g., 10 hours at fps) so `VideoView` can seek by
        // workspace `Clock` as live frames advance.
        let fps = fps.max(1.0);
        let count = (fps * 3600.0) as usize;
        let times: Vec<f64> = (0..count.min(200_000)).map(|i| i as f64 / fps).collect();
        let info = VideoInfo {
            path: PathBuf::from("live://cam0"),
            width: width.max(16),
            height: height.max(16),
            times: FrameTimes::from_times(times),
            format: "Live QUIC Video".into(),
        };
        Self { info, ring }
    }
}

impl VideoSource for LiveVideoSource {
    fn info(&self) -> &VideoInfo {
        &self.info
    }

    fn frame(&mut self, index: usize) -> VideoResult<Frame> {
        let guard = self.ring.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(frame) = guard.get_or_latest(index) {
            return Ok(frame);
        }
        // Before the first live frame arrives, return a clean dark placeholder frame matching dims.
        let w = self.info.width;
        let h = self.info.height;
        let mut rgba = vec![0u8; (w * h * 4) as usize];
        for px in rgba.chunks_exact_mut(4) {
            px[0] = 18;
            px[1] = 20;
            px[2] = 24;
            px[3] = 255;
        }
        Ok(Frame { index, time: 0.0, width: w, height: h, rgba: Arc::new(rgba) })
    }
}

/// Encoded packet queued to the background decoder thread.
pub struct EncodedVideoPacket {
    pub index: usize,
    pub pts_ns: u64,
    pub codec: String,
    pub bytes: Vec<u8>,
}

/// Handle to push compressed QUIC video frames into the background OpenH264 decoder thread.
#[derive(Clone)]
pub struct LiveVideoDecoder {
    tx: mpsc::Sender<EncodedVideoPacket>,
    ring: Arc<Mutex<LiveVideoRing>>,
}

impl LiveVideoDecoder {
    pub fn spawn(width: u32, height: u32, capacity: usize) -> Self {
        let ring = Arc::new(Mutex::new(LiveVideoRing::new(width, height, capacity)));
        // Bounded queue of 8 frames (MoQ drop-oldest backpressure on slow decode).
        let (tx, mut rx) = mpsc::channel::<EncodedVideoPacket>(8);
        let ring_bg = ring.clone();
        std::thread::Builder::new()
            .name("dspk-live-vdec".into())
            .spawn(move || {
                let mut h264 = Decoder::new().ok();
                while let Some(pkt) = rx.blocking_recv() {
                    if pkt.codec == "h264-annexb"
                        && let Some(dec) = h264.as_mut()
                        && let Ok(Some(yuv)) = dec.decode(&pkt.bytes)
                    {
                        let (w, h) = yuv.dimensions();
                        let mut rgba = vec![0u8; w * h * 4];
                        yuv.write_rgba8(&mut rgba);
                        let frame = Frame {
                            index: pkt.index,
                            time: pkt.pts_ns as f64 / 1e9,
                            width: w as u32,
                            height: h as u32,
                            rgba: Arc::new(rgba),
                        };
                        ring_bg.lock().unwrap_or_else(|e| e.into_inner()).push(frame);
                    }
                }
            })
            .expect("spawn dspk-live-vdec");
        Self { tx, ring }
    }

    pub fn ring(&self) -> Arc<Mutex<LiveVideoRing>> {
        self.ring.clone()
    }

    /// Non-blocking enqueue: drops the packet if the decoder is behind so live video never lags.
    pub fn try_push(&self, pkt: EncodedVideoPacket) {
        if self.tx.try_send(pkt).is_err() {
            self.ring.lock().unwrap_or_else(|e| e.into_inner()).dropped_count += 1;
        }
    }
}

#[allow(dead_code)]
fn _assert_video_error_used(_: VideoError) {}
