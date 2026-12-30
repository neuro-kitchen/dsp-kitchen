//! A recording of a core as a viewer sees it: [`CoreSignal`] is a [`SignalBackend`] whose views are
//! asked for through kitchen's runtime API (`source.view`), whether the core is in this process, in
//! another program or on a server. The viewer draws it as it draws a recording it opened.
//!
//! - **In the core's own process** take the core's signal itself (`dspk_core::Views::signal`): it
//!   is the object this one would ask, with no message in between.
//! - **Elsewhere** each view is one request on a stream of its own, over the [`Runtime`] given
//!   (`kitchen_server::Reconnecting`, a page's link): one no longer wanted is cancelled, and the
//!   server stops working on it; of those waiting the newest goes first; after a lost connection
//!   views are asked for again by the link.
//! - **Overviews**: the core tells how far one is, so nothing is asked again and again.
//!
//! Which of the two paths a program draws through is [`ViewsBy`].

use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::task::{Context, Poll, Wake, Waker};

use dspk::view::{Envelope, OnProgress, Progress, SignalBackend, View};
use dspk_ops::base::{DspError, DspResult, RecordingInfo, RecordingSource};
use kitchen_client::{
    Answer, Caller, Cancel, Change, Event, Events, Overview, OverviewState, Processing, Request, Runtime, RuntimeError,
    SourceView, Viewed, Watched,
};
use kitchen_threads::lock;
use serde_json::{Value, json};

/// The setting that says which path draws the views: `core`, or `direct` (as when it is not set).
pub const VIEWS_SETTING: &str = "DSPK_VIEWS";

/// Values one request of samples asks for at most.
const READ_VALUES: u64 = 4 << 20;

/// No sample was looked at.
const NOWHERE: u64 = u64::MAX;

/// Through what a program draws its views.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ViewsBy {
    /// Recordings opened by the program itself, or dspk's own protocol to a server.
    #[default]
    Direct,
    /// The core: its signals in its own process, the runtime API elsewhere.
    Core,
}

impl ViewsBy {
    /// What [`VIEWS_SETTING`] says; one that says something else is told of and is `direct`.
    pub fn from_env() -> Self {
        let Ok(said) = std::env::var(VIEWS_SETTING) else { return Self::Direct };
        Self::parse(&said).unwrap_or_else(|| {
            tracing::warn!("{VIEWS_SETTING}={said}: it is core or direct");
            Self::Direct
        })
    }

    fn parse(said: &str) -> Option<Self> {
        match said {
            "" | "direct" => Some(Self::Direct),
            "core" => Some(Self::Core),
            _ => None,
        }
    }
}

/// `e` as whoever draws hears it.
fn heard(e: RuntimeError) -> DspError {
    DspError::Io(format!("core: {e}"))
}

/// The time views are ordered by: milliseconds, so what is asked for last is made first, whoever
/// asks.
fn now() -> u64 {
    #[cfg(target_family = "wasm")]
    return js_sys::Date::now() as u64;
    #[cfg(not(target_family = "wasm"))]
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |t| t.as_millis() as u64)
}

/// What a recording is asked for through.
struct Reached {
    runtime: Arc<dyn Runtime>,
    caller: Caller,
    /// As the core's `sources` names it.
    path: String,
    source: String,
    info: RecordingInfo,
}

impl Reached {
    fn request(&self, channels: &[usize], samples: Range<u64>, width: usize) -> DspResult<SourceView> {
        let too_large = |_| DspError::Io("core: a view larger than any screen".into());
        let rows: Vec<u32> = channels.iter().map(|&c| u32::try_from(c)).collect::<Result<_, _>>().map_err(too_large)?;
        Ok(SourceView {
            path: self.path.clone(),
            source: self.source.clone(),
            rows,
            start: samples.start,
            end: samples.end,
            width: u32::try_from(width).map_err(too_large)?,
            order: now(),
            ..Default::default()
        })
    }

    /// Samples of `channels` through `processing`, channel after channel into `out`, in requests of
    /// a size one answer holds.
    fn read(
        &self,
        processing: Option<&Processing>,
        channels: &[usize],
        samples: Range<u64>,
        out: &mut [f32],
    ) -> DspResult<()> {
        let n = samples.end.saturating_sub(samples.start) as usize;
        if out.len() != channels.len() * n {
            return Err(DspError::ShapeMismatch { expected: vec![channels.len(), n], actual: vec![out.len()] });
        }
        if out.is_empty() {
            return Ok(());
        }
        let step = (READ_VALUES / channels.len() as u64).max(1);
        let mut start = samples.start;
        while start < samples.end {
            let end = (start + step).min(samples.end);
            let piece = (end - start) as usize;
            let request = SourceView { processing: processing.cloned(), ..self.request(channels, start..end, piece)? };
            let seen = self.runtime.view_source(&self.caller, request, &Cancel::default()).map_err(heard)?;
            if seen.reduced || seen.values.len() != channels.len() * piece {
                return Err(DspError::Io("core: not the samples asked for".into()));
            }
            let at = (start - samples.start) as usize;
            for (row, values) in seen.values.chunks_exact(piece).enumerate() {
                out[row * n + at..row * n + at + piece].copy_from_slice(values);
            }
            start = end;
        }
        Ok(())
    }
}

/// A core's recording as stored, read a piece at a time: for a window of waveforms or the value
/// under the cursor. A whole recording is worked on where it is.
pub struct CoreSource(Arc<Reached>);

impl RecordingSource for CoreSource {
    fn info(&self) -> &RecordingInfo {
        &self.0.info
    }

    fn read(&self, channels: &[usize], samples: Range<u64>, out: &mut [f32]) -> DspResult<()> {
        self.0.read(None, channels, samples, out)
    }
}

/// A signal of a core's recording, stored or processed, through the runtime API.
pub struct CoreSignal {
    reached: Arc<Reached>,
    processing: Option<Processing>,
    overview: Arc<Followed>,
    /// Where the viewer looks, said with the views that follow.
    focus: AtomicU64,
    /// How fast it plays (the bits of a number), said with the next view.
    speed: AtomicU64,
}

impl CoreSignal {
    /// The signal `source` (`""`: the default) of the recording at `path`, as the core's `sources`
    /// names it. Blocking.
    ///
    /// # Errors
    ///
    /// When the core does not have it, or cannot be reached.
    pub fn open(runtime: Arc<dyn Runtime>, caller: Caller, path: &str, source: &str) -> DspResult<Self> {
        let body = json!({ "path": path, "source": source });
        let request = Request::AppCall { method: "recording.info".into(), body };
        let not_told = || DspError::Io(format!("core: it does not say what {path} is"));
        let told = match runtime.call(&caller, request).map_err(heard)? {
            Answer::AppAnswer { body } => body,
            _ => return Err(not_told()),
        };
        let source = told["source"].as_str().unwrap_or(source).to_string();
        let info = serde_json::from_value(told["info"].clone()).map_err(|_| not_told())?;
        Ok(Self::of(Arc::new(Reached { runtime, caller, path: path.into(), source, info }), None))
    }

    fn of(reached: Arc<Reached>, processing: Option<Processing>) -> Self {
        Self { reached, processing, overview: Arc::default(), focus: AtomicU64::new(NOWHERE), speed: AtomicU64::new(0) }
    }

    /// The same recording through `ops` (pipeline nodes in JSON, in order) over `channels` (none:
    /// all). Nothing is asked for yet.
    ///
    /// # Errors
    ///
    /// For an op that is not JSON.
    pub fn processed(&self, channels: &[usize], ops: &[String]) -> DspResult<Self> {
        let not_a_node = |e: serde_json::Error| DspError::Io(format!("an op that is not a pipeline node: {e}"));
        let nodes: Vec<Value> =
            ops.iter().map(|op| serde_json::from_str(op)).collect::<Result<_, _>>().map_err(not_a_node)?;
        let rows = channels.iter().map(|&c| c as u32).collect();
        Ok(Self::of(self.reached.clone(), Some(Processing { rows, nodes })))
    }

    /// The recording as stored.
    pub fn source(&self) -> Arc<CoreSource> {
        Arc::new(CoreSource(self.reached.clone()))
    }

    /// [`SignalBackend::view_cancellable`], woken by the cancel instead of looking for it: for a
    /// program that has kitchen's own. A view that was cancelled leaves `out` as it was.
    ///
    /// # Errors
    ///
    /// When the core refuses the view, or cannot be reached.
    pub fn view_until(&self, view: &View, out: &mut Envelope, cancel: &Cancel) -> DspResult<()> {
        if cancel.is_cancelled() {
            return Ok(());
        }
        let focus = Some(self.focus.load(Ordering::Relaxed)).filter(|&sample| sample != NOWHERE);
        let request = SourceView {
            processing: self.processing.clone(),
            focus,
            speed: f64::from_bits(self.speed.swap(0, Ordering::Relaxed)),
            ..self.reached.request(&view.channels, view.start..view.end, view.width)?
        };
        let seen = match self.reached.runtime.view_source(&self.reached.caller, request, cancel) {
            Err(_) if cancel.is_cancelled() => return Ok(()),
            seen => seen.map_err(heard)?,
        };
        let complete = seen.complete;
        take(seen, view, out)?;
        if !complete {
            self.follow();
        }
        Ok(())
    }

    /// Hears from the core how far the overview is, until it is whole.
    fn follow(&self) {
        let overview = Overview {
            path: self.reached.path.clone(),
            source: self.reached.source.clone(),
            processing: self.processing.clone(),
        };
        self.overview.follow(&self.reached, Watched { overviews: vec![overview], ..Default::default() });
    }
}

/// Puts what was seen of `view` into `out`: samples are moved, columns copied into its buffer.
fn take(seen: Viewed, view: &View, out: &mut Envelope) -> DspResult<()> {
    let rows = view.channels.len();
    let columns = if seen.reduced { view.width } else { view.samples() as usize };
    if seen.values.len() != rows * columns * if seen.reduced { 2 } else { 1 } {
        return Err(DspError::Io(format!("core: {} values for {rows} channels", seen.values.len())));
    }
    if !seen.reduced {
        *out = Envelope::Samples(seen.values);
        return Ok(());
    }
    let mut values = match std::mem::replace(out, Envelope::Samples(Vec::new())) {
        Envelope::Columns { values, .. } => values,
        Envelope::Samples(_) => Vec::new(),
    };
    values.clear();
    values.extend_from_slice(seen.values.as_chunks::<2>().0);
    *out = Envelope::Columns { values, complete: seen.complete };
    Ok(())
}

impl SignalBackend for CoreSignal {
    fn info(&self) -> &RecordingInfo {
        &self.reached.info
    }

    fn view(&self, view: &View, out: &mut Envelope) -> DspResult<()> {
        self.view_until(view, out, &Cancel::default())
    }

    fn view_cancellable(&self, view: &View, out: &mut Envelope, cancel: &AtomicBool) -> DspResult<()> {
        if cancel.load(Ordering::Relaxed) {
            return Ok(());
        }
        #[cfg(target_family = "wasm")]
        return self.view(view, out);
        #[cfg(not(target_family = "wasm"))]
        with_flag(cancel, |cancel| self.view_until(view, out, cancel))
    }

    /// Through the processing too, as a processed signal in this process reads.
    fn read(&self, channels: &[usize], samples: Range<u64>, out: &mut [f32]) -> DspResult<()> {
        self.reached.read(self.processing.as_ref(), channels, samples, out)
    }

    fn playing(&self, speed: f64) {
        self.speed.store(speed.to_bits(), Ordering::Relaxed);
    }

    fn focus(&self, sample: u64) {
        self.focus.store(sample, Ordering::Relaxed);
    }

    /// The core prepares what is looked at.
    fn prepare(&self, _start: u64, _end: u64) -> DspResult<()> {
        Ok(())
    }

    fn progress(&self) -> Progress {
        let total = self.reached.info.samples;
        Progress { filled: 0..0, done: lock(&self.overview.state).done.min(total), total }
    }

    fn built(&self, columns: usize) -> Vec<bool> {
        let state = lock(&self.overview.state);
        let parts = state.built.len();
        if parts == 0 {
            return vec![false; columns];
        }
        // Built when every part it touches is
        let touched = |x: usize| x * parts / columns..((x + 1) * parts).div_ceil(columns);
        (0..columns).map(|x| state.built[touched(x)].iter().all(|&built| built)).collect()
    }

    fn watch(&self, on_progress: OnProgress) {
        lock(&self.overview.listeners).push(on_progress);
        self.follow();
    }
}

/// Runs `ask` with a cancel that is given when `flag` is set. A flag tells nobody when it is set, so
/// it is looked at, on a thread that is there only while the answer is waited for.
#[cfg(not(target_family = "wasm"))]
fn with_flag<T>(flag: &AtomicBool, ask: impl FnOnce(&Cancel) -> T) -> T {
    const LOOK: std::time::Duration = std::time::Duration::from_millis(2);
    let cancel = Cancel::default();
    let (answered, waits) = std::sync::mpsc::channel::<()>();
    std::thread::scope(|threads| {
        let given = cancel.clone();
        let looks = move || {
            while waits.recv_timeout(LOOK) == Err(std::sync::mpsc::RecvTimeoutError::Timeout) {
                if flag.load(Ordering::Relaxed) {
                    given.cancel();
                    return;
                }
            }
        };
        // Without the thread the answer is waited for to its end
        let _ = std::thread::Builder::new().name("dspk-view-flag".into()).spawn_scoped(threads, looks);
        let answer = ask(&cancel);
        drop(answered);
        answer
    })
}

/// How far a signal's overview is, as the core told last.
#[derive(Default)]
struct Followed {
    state: Mutex<OverviewState>,
    listeners: Mutex<Vec<OnProgress>>,
    /// Whether a subscription is under way.
    hears: AtomicBool,
    /// Given when the signal goes: its subscription ends.
    gone: Cancel,
}

impl Followed {
    fn follow(self: &Arc<Self>, reached: &Arc<Reached>, watch: Watched) {
        if self.hears.swap(true, Ordering::SeqCst) {
            return;
        }
        let (me, reached, gone) = (Arc::downgrade(self), reached.clone(), self.gone.clone());
        let listens = move || {
            let events = reached.runtime.subscribe(&reached.caller, watch);
            // For the connection alone: a signal that went is not kept by this
            drop(reached);
            match events {
                Ok(events) => hear(&me, events, &gone),
                Err(e) => tracing::warn!("an overview is not followed: {e}"),
            }
            if let Some(me) = me.upgrade() {
                me.hears.store(false, Ordering::SeqCst);
            }
        };
        if let Err(e) = spawn("dspk-overview", listens) {
            tracing::warn!("an overview is not followed: {e}");
            self.hears.store(false, Ordering::SeqCst);
        }
    }

    fn told(&self, state: OverviewState) {
        let progress = Progress { filled: 0..0, done: state.done, total: state.total };
        *lock(&self.state) = state;
        // Not with the list held: a listener may ask for something here
        let listeners: Vec<OnProgress> = lock(&self.listeners).clone();
        for listener in listeners {
            listener(progress.clone());
        }
    }
}

impl Drop for CoreSignal {
    fn drop(&mut self) {
        self.overview.gone.cancel();
    }
}

/// Tells `followed` of each event, until the overview is whole, the core ends it or `gone` is given.
fn hear(followed: &Weak<Followed>, mut events: Events, gone: &Cancel) {
    while let Some(event) = next(&mut events, gone) {
        // `Missed` after a lost connection: where it is now comes next
        let Change::Overview { state, .. } = event.change else { continue };
        let Some(followed) = followed.upgrade() else { return };
        let whole = state.is_whole();
        followed.told(state);
        if whole {
            return;
        }
    }
}

/// The next event, asleep until it comes; `None` when there is none, or `gone` is given.
fn next(events: &mut Events, gone: &Cancel) -> Option<Event> {
    struct Unpark(std::thread::Thread);
    impl Wake for Unpark {
        fn wake(self: Arc<Self>) {
            self.0.unpark();
        }
    }
    let waker = Waker::from(Arc::new(Unpark(std::thread::current())));
    let mut cx = Context::from_waker(&waker);
    let mut gone = std::pin::pin!(gone.cancelled());
    loop {
        if gone.as_mut().poll(&mut cx).is_ready() {
            return None;
        }
        if let Poll::Ready(event) = events.poll_next(&mut cx) {
            return event;
        }
        std::thread::park();
    }
}

/// Runs `work` on a thread of its own: a computer's, or a page's worker.
fn spawn(name: &str, work: impl FnOnce() + Send + 'static) -> std::io::Result<()> {
    #[cfg(not(target_family = "wasm"))]
    return std::thread::Builder::new().name(name.into()).spawn(work).map(|_| ());
    #[cfg(all(target_family = "wasm", target_feature = "atomics"))]
    return wasm_thread::Builder::new().name(name.into()).spawn(work).map(|_| ());
    #[cfg(all(target_family = "wasm", not(target_feature = "atomics")))]
    {
        let _ = (name, work);
        Err(std::io::Error::other("this build of the page has no web workers"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_setting_is_core_or_direct() {
        assert_eq!(ViewsBy::parse("core"), Some(ViewsBy::Core));
        assert_eq!((ViewsBy::parse("direct"), ViewsBy::parse("")), (Some(ViewsBy::Direct), Some(ViewsBy::Direct)));
        assert_eq!(ViewsBy::parse("both"), None);
        assert_eq!(ViewsBy::default(), ViewsBy::Direct);
    }

    #[test]
    fn a_flag_set_while_an_answer_is_waited_for_cancels_it() {
        let flag = AtomicBool::new(false);
        let cancelled = with_flag(&flag, |cancel| {
            flag.store(true, Ordering::Relaxed);
            let since = std::time::Instant::now();
            while !cancel.is_cancelled() && since.elapsed().as_secs() < 10 {
                std::thread::yield_now();
            }
            cancel.is_cancelled()
        });
        assert!(cancelled);
        assert!(!with_flag(&AtomicBool::new(false), |cancel| cancel.is_cancelled()));
    }
}
