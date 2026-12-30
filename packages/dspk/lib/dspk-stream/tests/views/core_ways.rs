//! What a core's views do beyond being the same as the others: a whitening, a request that is
//! dropped, a connection that is lost.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use dspk::io::sources::{MAIN, single_source};
use dspk::io::{Format, SourceEntry};
use dspk::view::{Envelope, LocalSignal, SignalBackend, View};
use dspk_core::Plug;
use dspk_ops::base::{DspResult, MemoryOrder, RecordingInfo, RecordingSource, SampleFormat, SampleRate};
use dspk_pipeline::view::ProcessedChains;
use dspk_stream::CoreSignal;
use kitchen_client::Processing;

use super::served::{Served, write};
use super::{CHANNELS, GROUP, SAMPLES, WAIT, assert_same, recording, view_of, views};

fn folder(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("dspk-stream-core-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir.canonicalize().unwrap()
}

fn until(what: &str, there: impl Fn() -> bool) {
    let since = Instant::now();
    while !there() {
        assert!(since.elapsed() < WAIT, "{what}: never");
        std::thread::sleep(Duration::from_millis(5));
    }
}

fn values(envelope: &Envelope) -> Vec<f32> {
    match envelope {
        Envelope::Samples(values) => values.clone(),
        Envelope::Columns { values, .. } => values.iter().flatten().copied().collect(),
    }
}

/// A whitening is fitted once, so everybody who asks the core draws the same bits. The app's own
/// chain fits another one, on sums that a device may add in another order: the same to a few parts
/// in ten thousand.
#[test]
fn a_whitened_view_is_the_same_for_everybody() {
    let dir = folder("whitened");
    write(recording().as_ref(), &dir.join("rec.bin"));
    let served = Served::new(&dir, Vec::new());
    let ops = [r#"{"op": "scale", "alpha": 0.5, "beta": 0.0}"#, r#"{"op": "whiten", "fit_s": 0.5}"#].map(String::from);
    let steps = Processing {
        rows: GROUP.iter().map(|&c| c as u32).collect(),
        nodes: ops.iter().map(|op| serde_json::from_str(op).unwrap()).collect(),
    };
    let own = |steps| {
        let signal = served.core.views().signal(&dir.join("rec.bin"), "", steps).unwrap();
        // As the app does with what it draws: the overview is built from here on
        signal.focus(0);
        signal
    };
    let (_stored, core) = (own(None), own(Some(&steps)));
    let api = served.in_process("rec.bin").processed(&GROUP, &ops).unwrap();
    let quic = served.over_quic("rec.bin").processed(&GROUP, &ops).unwrap();

    let raw: Arc<dyn SignalBackend> = Arc::new(LocalSignal::open(recording(), None).unwrap());
    raw.prepare(0, SAMPLES).unwrap();
    let own = ProcessedChains::new(dir.clone()).make(raw, recording(), &GROUP, &ops).unwrap();
    for (name, view) in views() {
        let want = view_of(core.as_ref(), &view, name);
        assert_same(&view_of(&api, &view, name), &want, &format!("{name}, whitened, through the runtime"));
        assert_same(&view_of(&quic, &view, name), &want, &format!("{name}, whitened, over QUIC"));
        let (own, want) = (values(&view_of(own.as_ref(), &view, name)), values(&want));
        assert_eq!(own.len(), want.len());
        let most = want.iter().fold(1.0f32, |most, v| most.max(v.abs()));
        for (at, (a, b)) in own.iter().zip(&want).enumerate() {
            assert!((a - b).abs() <= 1e-3 * most, "{name}: value {at} is {b}, the app's own {a}");
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// What is read through a signal, over the network too: any size, stored or processed.
#[test]
fn samples_are_read_as_they_are_where_the_recording_is() {
    let dir = folder("read");
    write(recording().as_ref(), &dir.join("rec.bin"));
    let served = Served::new(&dir, Vec::new());
    let quic = served.over_quic("rec.bin");
    let read = |signal: &dyn SignalBackend, channels: &[usize], samples: std::ops::Range<u64>| {
        let mut out = vec![0.0f32; channels.len() * (samples.end - samples.start) as usize];
        signal.read(channels, samples, &mut out).unwrap();
        out
    };
    let mut want = vec![0.0f32; 2 * SAMPLES as usize];
    recording().read(&[4, 1], 0..SAMPLES, &mut want).unwrap();
    assert_eq!(read(&quic, &[4, 1], 0..SAMPLES), want);
    let doubled = quic.processed(&[], &[r#"{"op": "scale", "alpha": 2.0, "beta": 0.0}"#.into()]).unwrap();
    let want: Vec<f32> = read(&quic, &[3], 500..900).iter().map(|v| 2.0 * v).collect();
    assert_eq!(read(&doubled, &[3], 500..900), want);
    let _ = std::fs::remove_dir_all(&dir);
}

// ---- A recording that takes long to read ----

/// Pieces read for views.
static READ: AtomicUsize = AtomicUsize::new(0);
/// Channels and samples of the slow recording: eight pieces of what a view reads at once.
const SLOW: (usize, u64) = (16, 1 << 21);

struct Slow(RecordingInfo);

impl RecordingSource for Slow {
    fn info(&self) -> &RecordingInfo {
        &self.0
    }

    fn read(&self, channels: &[usize], _: std::ops::Range<u64>, out: &mut [f32]) -> DspResult<()> {
        // The overview's builder reads every channel, and is not what is looked at here
        if channels.len() < SLOW.0 {
            READ.fetch_add(1, Ordering::SeqCst);
            std::thread::sleep(Duration::from_millis(300));
        }
        out.fill(1.0);
        Ok(())
    }
}

struct SlowFormat;

impl Format for SlowFormat {
    fn name(&self) -> &'static str {
        "slow"
    }

    fn detect(&self, path: &Path) -> bool {
        path.extension().is_some_and(|e| e == "slow")
    }

    fn sources(&self, path: &Path) -> DspResult<Vec<SourceEntry>> {
        Ok(vec![single_source(self.open(path, MAIN)?.as_ref())])
    }

    fn open(&self, _: &Path, _: &str) -> DspResult<Box<dyn RecordingSource>> {
        let rate = SampleRate::new(30_000.0)?;
        let order = MemoryOrder::ChannelMajor;
        Ok(Box::new(Slow(RecordingInfo::new("slow", SLOW.0, SLOW.1, rate, SampleFormat::F32, order))))
    }
}

struct SlowPlug;

impl Plug for SlowPlug {
    fn formats(&self) -> &'static [&'static dyn Format] {
        &[&SlowFormat]
    }
}

/// A viewer that scrolled on drops its request: the caller waits no longer, and the core stops
/// reading, over the network too.
#[test]
fn a_dropped_request_stops_the_work() {
    let dir = folder("dropped");
    std::fs::write(dir.join("rec.slow"), "slow").unwrap();
    let served = Served::new(&dir, vec![Arc::new(SlowPlug)]);
    // Finer than any overview: every sample is read, in eight pieces
    let view = View { channels: (1..SLOW.0).collect(), start: 0, end: SLOW.1, width: SLOW.1 as usize / 32 };
    for (what, signal) in [("in process", served.in_process("rec.slow")), ("QUIC", served.over_quic("rec.slow"))] {
        READ.store(0, Ordering::SeqCst);
        let stop = AtomicBool::new(false);
        std::thread::scope(|threads| {
            let asked = threads.spawn(|| {
                let mut out = Envelope::Samples(vec![7.0]);
                signal.view_cancellable(&view, &mut out, &stop).unwrap();
                out
            });
            until("the view is begun", || READ.load(Ordering::SeqCst) > 0);
            stop.store(true, Ordering::SeqCst);
            assert_eq!(asked.join().unwrap(), Envelope::Samples(vec![7.0]), "{what}: left as it was");
        });
        // Longer than all eight pieces take: what goes on would show
        std::thread::sleep(Duration::from_millis(3_000));
        let read = READ.load(Ordering::SeqCst);
        assert!(read < 6, "{what}: {read} pieces were read of a view nobody waits for");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// A connection that is lost and comes back: views go on, and so does the word of the overview.
#[test]
fn a_client_that_comes_back_goes_on() {
    let dir = folder("back");
    write(recording().as_ref(), &dir.join("rec.bin"));
    let mut served = Served::new(&dir, Vec::new());
    let signal = served.over_quic("rec.bin");
    let view = View { channels: (0..CHANNELS).collect(), start: 3_000, end: 3_400, width: 800 };
    let before = view_of(&signal, &view, "before");

    served.stop();
    served.again();
    assert_same(&view_of(&signal, &view, "after"), &before, "after the connection was lost");

    let told = Arc::new(AtomicBool::new(false));
    let hears = told.clone();
    signal.watch(Arc::new(move |p| hears.store(p.done == p.total, Ordering::SeqCst)));
    until("the overview is told whole", || told.load(Ordering::SeqCst));
    assert_eq!(signal.progress().done, SAMPLES);
    assert!(signal.built(10).iter().all(|&built| built));
    let _ = std::fs::remove_dir_all(&dir);
}

/// The signals a program that draws holds are the core's own, not copies.
#[test]
fn the_core_hands_over_the_signal_it_answers_from() {
    let dir = folder("shared");
    write(recording().as_ref(), &dir.join("rec.bin"));
    let served = Served::new(&dir, Vec::new());
    let path = dir.join("rec.bin");
    let signal = || served.core.views().signal(&path, "", None).unwrap();
    assert!(Arc::ptr_eq(&signal(), &signal()));
    let api: CoreSignal = served.in_process("rec.bin");
    assert_eq!(api.info(), signal().info());
    let _ = std::fs::remove_dir_all(&dir);
}
