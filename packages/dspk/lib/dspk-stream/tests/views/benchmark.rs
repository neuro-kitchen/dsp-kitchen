//! The old paths and the core's side by side: the first picture, a scroll of 200 steps, a zoom, what
//! is allocated per view, and the processor's time at rest. Run by name, on its own:
//!
//! ```text
//! cargo vt -- --ignored --nocapture views_side_by_side
//! DSPK_BENCH_FILE=/data/rec.zarr cargo vt -- --ignored --nocapture views_side_by_side
//! ```
//!
//! The file is in one of dspk's generic formats: raw numbers with their description beside them, Zarr.
//! Without one: 32 channels of 30 s at 30 kHz, made for it. A file is only read; what views keep
//! beside it (`.dspk/`) is what the app keeps. Allocations are the whole process's, a server's too
//! when it is in it, as it is here.

use std::alloc::{GlobalAlloc, Layout, System};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use dspk::io::CachedRecording;
use dspk::view::{Envelope, LocalSignal, SignalBackend, View};
use dspk_ops::base::{MemoryRecording, RecordingSource};
use dspk_pipeline::view::ProcessedChains;
use dspk_stream::transport::{OpenRecording, RemoteSignal};
use kitchen_client::Processing;

use super::served::{Served, write};
use super::{device, quic};

const STEPS: usize = 200;
const WIDTH: usize = 1600;
/// The scrolled window, in seconds; a step is a twentieth of it.
const WINDOW: f64 = 1.0;
const REST: Duration = Duration::from_secs(10);
const OPS: [&str; 2] = [r#"{"op": "car"}"#, r#"{"op": "iir", "band": "highpass", "cutoff": [300.0]}"#];

/// Counts the bytes asked for, then asks the system for them.
struct Counting;

static ALLOCATED: AtomicU64 = AtomicU64::new(0);

// SAFETY: every call goes to the system's allocator as it came
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATED.fetch_add(layout.size() as u64, Ordering::Relaxed);
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        ALLOCATED.fetch_add(layout.size() as u64, Ordering::Relaxed);
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, at: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        ALLOCATED.fetch_add(size as u64, Ordering::Relaxed);
        unsafe { System.realloc(at, layout, size) }
    }

    unsafe fn dealloc(&self, at: *mut u8, layout: Layout) {
        unsafe { System.dealloc(at, layout) }
    }
}

#[global_allocator]
static COUNTING: Counting = Counting;

/// The processor's time this process used, in seconds; nothing where it is not told.
fn processor_seconds() -> Option<f64> {
    let stat = std::fs::read_to_string("/proc/self/stat").ok()?;
    // After the name, which may hold spaces: the 12th and 13th fields, in hundredths
    let mut fields = stat.rsplit_once(')')?.1.split_whitespace().skip(11);
    let mut next = || fields.next()?.parse::<f64>().ok();
    Some((next()? + next()?) / 100.0)
}

fn open(path: &Path) -> Arc<dyn RecordingSource> {
    let recording = dspk::io::formats().iter().find(|f| f.detect(path)).unwrap().open_default(path).unwrap();
    CachedRecording::wrap(recording, 16 << 20).into()
}

fn id_of(path: &Path) -> String {
    dspk::io::default_source(&dspk::io::sources(path).unwrap()).unwrap().id.clone()
}

/// A way to draw: its signals, stored and processed, opened when it is asked for.
struct Way {
    name: &'static str,
    #[allow(clippy::type_complexity)]
    open: Box<dyn Fn() -> [Arc<dyn SignalBackend>; 2]>,
}

struct Row {
    way: &'static str,
    what: &'static str,
    first: Duration,
    scroll: Vec<Duration>,
    zoom: Vec<Duration>,
    allocated: u64,
}

fn part(times: &mut [Duration], of_hundred: usize) -> f64 {
    times.sort();
    times[(times.len() * of_hundred / 100).min(times.len() - 1)].as_secs_f64() * 1e3
}

/// Draws as the trace view does: the same envelope again and again, the focus told first.
fn draw(signal: &dyn SignalBackend, view: &View, out: &mut Envelope) -> Duration {
    let since = Instant::now();
    signal.focus((view.start + view.end) / 2);
    signal.view(view, out).unwrap();
    since.elapsed()
}

fn measure(way: &'static str, what: &'static str, signal: &dyn SignalBackend, opened: Duration) -> Row {
    let (rate, total) = (signal.info().sample_rate_hz(), signal.info().samples);
    let channels: Vec<usize> = (0..signal.info().channel_count().min(64)).collect();
    let window = ((WINDOW * rate) as u64).min(total / 4).max(1);
    let mut out = Envelope::Samples(Vec::new());
    let from = total / 3;
    let view = |start: u64, len: u64| {
        let start = start.min(total - len);
        View { channels: channels.clone(), start, end: start + len, width: WIDTH }
    };
    let first = opened + draw(signal, &view(from, window), &mut out);
    // What it started in the background settles; a wide overview is waited for a little
    let since = Instant::now();
    while signal.progress().done < total && since.elapsed() < Duration::from_secs(5) {
        std::thread::sleep(Duration::from_millis(50));
    }
    let before = ALLOCATED.load(Ordering::Relaxed);
    let step = window / 20;
    let scroll: Vec<Duration> =
        (0..STEPS as u64).map(|i| draw(signal, &view(from + i * step, window), &mut out)).collect();
    let allocated = (ALLOCATED.load(Ordering::Relaxed) - before) / STEPS as u64;
    // From ten milliseconds to the whole recording
    let shortest = (0.01 * rate).max(1.0);
    let zoom = (0..20)
        .map(|i| {
            let len = shortest * (total as f64 / shortest).powf(f64::from(i) / 19.0);
            let len = (len as u64).clamp(1, total);
            draw(signal, &view((total / 2).saturating_sub(len / 2), len), &mut out)
        })
        .collect();
    Row { way, what, first, scroll, zoom, allocated }
}

/// The recording to draw, and the folder to remove after.
fn prepare(dir: &Path) -> PathBuf {
    if let Some(file) = std::env::var_os("DSPK_BENCH_FILE") {
        return PathBuf::from(file).canonicalize().unwrap();
    }
    let (channels, samples) = (32usize, 900_000usize);
    let data = (0..channels * samples).map(|i| ((i * 7919) % 1013) as f32 - 500.0).collect();
    let path = dir.join("rec.bin");
    write(&MemoryRecording::new("rec", data, channels, 30_000.0).unwrap(), &path);
    path.canonicalize().unwrap()
}

#[test]
#[ignore = "a measurement of about a minute"]
fn views_side_by_side() {
    dspk_stream::init();
    let dir = std::env::temp_dir().join(format!("dspk-views-benchmark-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let path = prepare(&dir);
    let (folder, name) = (path.parent().unwrap().to_path_buf(), path.file_name().unwrap().to_str().unwrap());
    let ops: Vec<String> = OPS.map(String::from).to_vec();

    // One overview file for all of them, so they draw from the same: built first
    let built = Instant::now();
    let signal = LocalSignal::open(open(&path), Some((&path, &id_of(&path)))).unwrap();
    signal.prepare(0, signal.info().samples).unwrap();
    println!(
        "{name}: {} channels, {:.0} s; its overview took {:.1} s",
        signal.info().channel_count(),
        signal.info().duration_sec(),
        built.elapsed().as_secs_f64()
    );
    drop(signal);

    let direct = {
        let (path, ops) = (path.clone(), ops.clone());
        move || -> [Arc<dyn SignalBackend>; 2] {
            let source = open(&path);
            let stored: Arc<dyn SignalBackend> =
                Arc::new(LocalSignal::open(source.clone(), Some((&path, &id_of(&path)))).unwrap());
            let chains = ProcessedChains::new(path.parent().unwrap());
            [stored.clone(), chains.make(stored, source, &[], &ops).unwrap()]
        }
    };
    let network = tokio::runtime::Runtime::new().unwrap();
    let old = {
        let (path, ops, handle) = (path.clone(), ops.clone(), network.handle().clone());
        move || -> [Arc<dyn SignalBackend>; 2] {
            let source = open(&path);
            let stored = LocalSignal::open(source.clone(), Some((&path, &id_of(&path)))).unwrap();
            let chains = Arc::new(ProcessedChains::new(path.parent().unwrap()));
            let recording = OpenRecording::new(source, Some(stored.pyramid().clone())).with_processor(chains);
            let session = handle.block_on(quic(device(Arc::new(recording))));
            let stored = RemoteSignal::new(session, handle.clone()).unwrap();
            let processed = stored.processed(Vec::new(), ops.clone());
            [Arc::new(stored), Arc::new(processed)]
        }
    };
    let served = Arc::new(Served::new(&folder, Vec::new()));
    let own = {
        let (served, path) = (served.clone(), path.clone());
        let nodes = ops.iter().map(|op| serde_json::from_str(op).unwrap()).collect();
        let steps = Processing { rows: Vec::new(), nodes };
        move || {
            let views = served.core.views();
            [views.signal(&path, "", None).unwrap(), views.signal(&path, "", Some(&steps)).unwrap()]
        }
    };
    let api = |over_quic: bool| {
        let (served, name, ops) = (served.clone(), name.to_string(), ops.clone());
        move || -> [Arc<dyn SignalBackend>; 2] {
            let stored = if over_quic { served.over_quic(&name) } else { served.in_process(&name) };
            let processed = stored.processed(&[], &ops).unwrap();
            [Arc::new(stored), Arc::new(processed)]
        }
    };
    let ways = [
        Way { name: "direct", open: Box::new(direct) },
        Way { name: "core, its signal", open: Box::new(own) },
        Way { name: "core, its API", open: Box::new(api(false)) },
        Way { name: "old QUIC", open: Box::new(old) },
        Way { name: "core over QUIC", open: Box::new(api(true)) },
    ];

    let mut rows = Vec::new();
    let mut rest = Vec::new();
    for way in &ways {
        let since = Instant::now();
        let signals = (way.open)();
        let opened = since.elapsed();
        for (what, signal) in ["stored", "processed"].into_iter().zip(&signals) {
            // What opens is counted once, with the stored signal
            let opened = if what == "stored" { opened } else { Duration::ZERO };
            rows.push(measure(way.name, what, signal.as_ref(), opened));
        }
        // At rest with everything open: the app's own way, and the core's farthest
        if ["direct", "core over QUIC"].contains(&way.name) {
            std::thread::sleep(Duration::from_secs(2));
            let before = processor_seconds();
            std::thread::sleep(REST);
            rest.push((way.name, processor_seconds().zip(before).map(|(now, before)| now - before)));
        }
    }

    println!("\ntimes in ms, median (95th of a hundred); allocated: KB per view of the scroll");
    println!("{:<18}{:<11}{:>9}{:>18}{:>18}{:>12}", "way", "signal", "first", "scroll", "zoom", "allocated");
    for row in &mut rows {
        let of = |times: &mut Vec<Duration>| format!("{:.2} ({:.2})", part(times, 50), part(times, 95));
        let (scroll, zoom) = (of(&mut row.scroll), of(&mut row.zoom));
        let first = row.first.as_secs_f64() * 1e3;
        let allocated = row.allocated as f64 / 1024.0;
        println!("{:<18}{:<11}{first:>9.1}{scroll:>18}{zoom:>18}{allocated:>12.0}", row.way, row.what);
    }
    for (way, seconds) in rest {
        match seconds {
            Some(seconds) => println!("at rest for {} s, {way}: {seconds:.2} s of processor time", REST.as_secs()),
            None => println!("at rest, {way}: this system does not tell"),
        }
    }
    drop(ways);
    drop(served);
    network.shutdown_background();
    let _ = std::fs::remove_dir_all(&dir);
}
