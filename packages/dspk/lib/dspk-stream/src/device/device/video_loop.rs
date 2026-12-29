//! A video source's run thread.

use super::*;

impl LiveDevice {
    /// Paced zero-transcode H.264 video publisher thread (`TAP_KIND_VIDEO`).
    /// Transmits zero bytes when no client is subscribed; drops oldest frames for slow clients.
    pub(super) fn video_run_loop(
        self: Arc<Self>,
        mut source: Mp4AnnexBSource,
        shared: Arc<RunShared>,
        stop: Arc<AtomicBool>,
    ) {
        let tap_name = source.meta().name.clone();
        let started = Instant::now();
        let mut last_bin_sec = u64::MAX;
        let mut frames_in_sec = 0u64;
        // A video-only device: this thread keeps the run's books and pushes the status
        let leads = self.sources.is_empty() && self.videos.first().is_some_and(|v| v.config.name == tap_name);
        let mut last_status = Instant::now();
        let mut arrivals: VecDeque<(Instant, u64)> = VecDeque::new();
        while !stop.load(Ordering::Relaxed) {
            let frame = match source.next_frame() {
                Ok(Some(f)) => f,
                Ok(None) => break,
                Err(e) => {
                    self.log(wire::LogLevel::Error, &format!("video:{tap_name}"), e.to_string());
                    break;
                }
            };
            // Hybrid sleep + 250 µs micro-spin pacing to eliminate Linux hrtimer wake-up jitter.
            let target = Duration::from_nanos(frame.pts_ns);
            let spin_guard = Duration::from_micros(250);
            loop {
                if stop.load(Ordering::Relaxed) {
                    break;
                }
                let elapsed = started.elapsed();
                if elapsed >= target {
                    break;
                }
                let rem = target - elapsed;
                if rem > spin_guard {
                    std::thread::sleep((rem - spin_guard).min(Duration::from_millis(4)));
                } else {
                    std::hint::spin_loop();
                }
            }
            if stop.load(Ordering::Relaxed) {
                break;
            }
            self.taps.publish_video(&tap_name, frame.index, frame.pts_ns, frame.keyframe, &frame.bytes);
            if leads {
                lock(&shared.run).head_sample = frame.index + 1;
            }
            {
                let now = Instant::now();
                arrivals.push_back((now, frame.bytes.len() as u64));
                while arrivals.front().is_some_and(|(t, _)| now.duration_since(*t) > RATE_WINDOW) {
                    arrivals.pop_front();
                }
                let window = now.duration_since(started).min(RATE_WINDOW).as_secs_f64().max(1e-3);
                let mut h = lock(&shared.health);
                h.video_frames += 1;
                h.video_fps = arrivals.len() as f64 / window;
                if self.sources.is_empty() {
                    h.throughput_bytes_per_s = arrivals.iter().map(|(_, b)| *b).sum::<u64>() as f64 / window;
                    h.frames_dropped = self.taps.dropped();
                }
            }
            if leads && last_status.elapsed() >= STATUS_EVERY {
                last_status = Instant::now();
                self.push_status();
            }
            let sec = frame.pts_ns / 1_000_000_000;
            frames_in_sec += 1;
            if sec != last_bin_sec {
                last_bin_sec = sec;
                let mut bins = lock(&self.timeline_bins);
                bins.push(TimelineBinRow {
                    device: self.config.name.clone(),
                    bin_idx: sec,
                    start_sample: frame.index,
                    end_sample: frame.index + 1,
                    min_val: 0.0,
                    max_val: frames_in_sec as f32,
                    rms: frame.bytes.len() as f32,
                    dropped: 0,
                });
                frames_in_sec = 0;
            }
        }
        if leads {
            lock(&shared.run).running = false;
        }
    }
}
