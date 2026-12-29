//! What a chain's background workers share (its overview's builder, its tile filler): they give
//! way to the views, stop when they keep failing, and tell the listeners no more often than a
//! view can draw.

use kitchen_threads::lock;

use super::*;

/// Values a background worker's pass holds: 16 MiB a buffer.
#[cfg(not(target_family = "wasm"))]
const BUILDER_VALUES: usize = 1 << 22;

/// The workers wait until this long after a view used the device, in seconds.
#[cfg(not(target_family = "wasm"))]
pub(super) const YIELD_TO_VIEWS_SECS: f64 = 0.3;

/// Failures in a row after which a worker stops for good.
#[cfg(not(target_family = "wasm"))]
const FAILURES_KEPT: u32 = 5;

/// The listeners are told of new pages at most this often.
const TELL_EVERY: std::time::Duration = std::time::Duration::from_millis(100);

/// When a view last used the device, or was drawn from the tiles while playing (any chain).
static VIEW_AT: Mutex<Option<Instant>> = Mutex::new(None);

/// A view uses the device now: the background workers wait.
pub(super) fn view_drawn() {
    *lock(&VIEW_AT) = Some(Instant::now());
}

/// Whether a view used the device a moment ago.
#[cfg(not(target_family = "wasm"))]
pub(super) fn views_active() -> bool {
    lock(&VIEW_AT).is_some_and(|t| t.elapsed().as_secs_f64() < YIELD_TO_VIEWS_SECS)
}

/// The values of an overview pass over `channels` whose chain settles over `halo` samples a side:
/// [`BUILDER_VALUES`], more when the halo would leave less room for samples than it takes itself.
#[cfg(not(target_family = "wasm"))]
pub(super) fn builder_values(channels: usize, halo: (usize, usize)) -> usize {
    BUILDER_VALUES.max(2 * channels * (halo.0 + halo.1 + 2 * READ_GRID as usize))
}

/// A worker's failures in a row.
#[cfg(not(target_family = "wasm"))]
#[derive(Default)]
pub(super) struct Failures(u32);

#[cfg(not(target_family = "wasm"))]
impl Failures {
    /// A pass worked.
    pub fn clear(&mut self) {
        self.0 = 0;
    }

    /// A pass failed with `e`: how long to wait before the next one, or `None` to stop (a chain
    /// that cannot run as it is, or [`FAILURES_KEPT`] failures in a row).
    pub fn retry_in(&mut self, e: &DspError) -> Option<std::time::Duration> {
        self.0 += 1;
        let stop = matches!(e, DspError::InvalidConfig(_)) || self.0 >= FAILURES_KEPT;
        (!stop).then(|| std::time::Duration::from_millis(200 * self.0 as u64))
    }
}

/// When to tell of what was built: at once, then every [`TELL_EVERY`] with what came in between.
#[derive(Default)]
struct Pace {
    told: Option<Instant>,
    waiting: Option<Range<u64>>,
}

impl Pace {
    fn add(&mut self, filled: Range<u64>) {
        self.waiting = Some(match self.waiting.take() {
            Some(w) => w.start.min(filled.start)..w.end.max(filled.end),
            None => filled,
        });
    }

    /// What to tell at `now`, if anything waits and it is time (or `last`: nothing follows).
    fn take(&mut self, now: Instant, last: bool) -> Option<Range<u64>> {
        if !last && self.told.is_some_and(|t| now.duration_since(t) < TELL_EVERY) {
            return None;
        }
        let filled = self.waiting.take()?;
        self.told = Some(now);
        Some(filled)
    }
}

/// Tells a pyramid's listeners of the pages built.
pub(super) struct Teller {
    pyramid: Arc<Pyramid>,
    listeners: Arc<Mutex<Vec<OnProgress>>>,
    pace: Pace,
}

impl Teller {
    pub fn new(pyramid: Arc<Pyramid>, listeners: Arc<Mutex<Vec<OnProgress>>>) -> Self {
        Self { pyramid, listeners, pace: Pace::default() }
    }

    /// The pages of `filled` were built.
    pub fn built(&mut self, filled: Range<u64>) {
        self.pace.add(filled);
        self.tell(false);
    }

    /// Tells what waits when it is time, or now when nothing follows (`last`).
    pub fn tell(&mut self, last: bool) {
        let Some(filled) = self.pace.take(Instant::now(), last) else { return };
        let progress = Progress { filled, done: self.pyramid.done_samples(), total: self.pyramid.samples() };
        let listeners: Vec<OnProgress> = lock(&self.listeners).clone();
        for cb in listeners {
            cb(progress.clone());
        }
    }
}

/// One thing to do later, put off each time it is asked for again.
#[cfg(not(target_family = "wasm"))]
struct Later(Mutex<Option<Instant>>);

#[cfg(not(target_family = "wasm"))]
impl Later {
    /// Asks for it at `at`; whether nobody waits for it yet (the caller then does).
    fn ask(&self, at: Instant) -> bool {
        lock(&self.0).replace(at).is_none()
    }

    /// How long to wait still at `now`; `None`: it is time (the next [`Self::ask`] starts anew).
    fn wait(&self, now: Instant) -> Option<std::time::Duration> {
        let mut at = lock(&self.0);
        let left = at.map(|t| t.saturating_duration_since(now)).filter(|d| !d.is_zero());
        if left.is_none() {
            *at = None;
        }
        left
    }
}

/// The clean-up of the device's memory pool that waits ([`Preview::release_unused_memory`]).
#[cfg(not(target_family = "wasm"))]
static CLEANUP: Later = Later(Mutex::new(None));

impl Preview {
    /// Asks the device's memory pool to give back what no buffer uses any more (a replaced
    /// chain's), after `delay` (the views drop the old chain when they draw the new one). One
    /// clean-up waits at a time: asked again before it ran, it is put off (a parameter being
    /// dragged replaces a chain per value). Off the browser, on a thread of its own.
    pub fn release_unused_memory(delay: std::time::Duration) {
        #[cfg(not(target_family = "wasm"))]
        {
            if !CLEANUP.ask(Instant::now() + delay) {
                return;
            }
            let spawned = std::thread::Builder::new().name("dspk-release".into()).spawn(|| {
                while let Some(left) = CLEANUP.wait(Instant::now()) {
                    std::thread::sleep(left);
                }
                if let Ok(client) = Self::client()
                    && let Err(e) = client.memory_cleanup()
                {
                    tracing::debug!("device memory cleanup: {e:?}");
                }
            });
            if spawned.is_err() {
                *lock(&CLEANUP.0) = None;
            }
        }
        #[cfg(target_family = "wasm")]
        let _ = delay;
    }

    /// Marks this chain's worker as `failed` (its views do not start it again; an edited chain is
    /// another preview, with workers of its own) and says so once.
    #[cfg(not(target_family = "wasm"))]
    pub(super) fn give_up(&self, failed: &AtomicBool, what: &str, e: &DspError) {
        if !failed.swap(true, Ordering::SeqCst) {
            tracing::warn!("the {what} of {} stopped: {e}", self.chain_name());
        }
    }

    /// The chain named for a log line: its ops and what they run on.
    #[cfg(not(target_family = "wasm"))]
    fn chain_name(&self) -> String {
        let ops: Vec<String> = self
            .recipe
            .2
            .iter()
            .map(|s| format!("{s:?}").split(|c: char| !c.is_alphanumeric()).next().unwrap_or_default().to_string())
            .collect();
        format!("[{}] over {} channels of {:?}", ops.join(", "), self.recipe.1.len(), self.source.info().name)
    }
}

#[cfg(all(test, not(target_family = "wasm")))]
mod tests {
    use std::time::Duration;

    use super::*;

    #[test]
    fn a_worker_stops_after_failures_in_a_row_or_a_chain_that_cannot_run() {
        let lost = DspError::ComputeError("lost".into());
        let mut failures = Failures::default();
        for _ in 1..FAILURES_KEPT {
            assert!(failures.retry_in(&lost).is_some());
        }
        failures.clear();
        for _ in 1..FAILURES_KEPT {
            assert!(failures.retry_in(&lost).is_some(), "a pass that worked starts the count anew");
        }
        assert!(failures.retry_in(&lost).is_none());
        assert!(Failures::default().retry_in(&DspError::InvalidConfig("halo".into())).is_none());
    }

    #[test]
    fn a_pass_holds_at_least_as_many_samples_as_its_halo() {
        assert_eq!(builder_values(4, (100, 100)), BUILDER_VALUES);
        let (channels, halo) = (384, (20_000, 20_000));
        let fixed = halo.0 + halo.1 + 2 * READ_GRID as usize;
        assert!(builder_values(channels, halo) / channels - fixed >= halo.0 + halo.1);
    }

    #[test]
    fn listeners_are_told_at_once_then_every_so_often_and_at_the_end() {
        let t0 = Instant::now();
        let mut pace = Pace::default();
        pace.add(10..20);
        assert_eq!(pace.take(t0, false), Some(10..20));
        pace.add(20..30);
        assert_eq!(pace.take(t0 + TELL_EVERY / 4, false), None);
        pace.add(0..10);
        assert_eq!(pace.take(t0 + TELL_EVERY, false), Some(0..30), "what came in between");
        pace.add(30..40);
        assert_eq!(pace.take(t0 + TELL_EVERY, true), Some(30..40), "nothing follows");
        assert_eq!(pace.take(t0 + 9 * TELL_EVERY, true), None, "told already");
    }

    #[test]
    fn a_cleanup_asked_again_is_put_off_and_runs_once() {
        let t0 = Instant::now();
        let ms = Duration::from_millis;
        let later = Later(Mutex::new(None));
        assert!(later.ask(t0 + ms(100)), "the first starts the wait");
        assert!(!later.ask(t0 + ms(150)), "one waits already");
        assert_eq!(later.wait(t0 + ms(100)), Some(ms(50)));
        assert_eq!(later.wait(t0 + ms(150)), None);
        assert!(later.ask(t0 + ms(300)), "done: the next one starts anew");
    }
}
