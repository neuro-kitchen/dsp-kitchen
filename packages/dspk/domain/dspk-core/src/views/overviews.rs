//! Who is told how far a signal's overview is. The signal tells this once for all of them, from the
//! thread that builds; nobody looks again and again.

use std::sync::{Arc, Mutex, MutexGuard, Once, Weak};

use dspk::view::SignalBackend;
use kitchen_client::{OverviewState, TellOverview};

/// Parts a signal is told of as built or not.
const PARTS: usize = 256;

/// Those who watch one signal's overview.
#[derive(Default)]
pub(crate) struct Told {
    listens: Once,
    watching: Mutex<Watching>,
}

#[derive(Default)]
struct Watching {
    tellers: Vec<TellOverview>,
    /// The samples covered when it was told last.
    done: u64,
}

impl Told {
    /// Tells `tell` where `signal`'s overview is, and from now on as it grows, until it is whole.
    pub(crate) fn add(self: &Arc<Self>, signal: &Arc<dyn SignalBackend>, tell: TellOverview) {
        // Not with the lock held: a builder that tells holds the signal's list and waits for ours.
        // Weak: the signal keeps this for as long as it lives
        self.listens.call_once(|| {
            let (told, seen): (Weak<Self>, Weak<dyn SignalBackend>) = (Arc::downgrade(self), Arc::downgrade(signal));
            signal.watch(Arc::new(move |_| {
                if let Some((told, signal)) = told.upgrade().zip(seen.upgrade()) {
                    told.grew(signal.as_ref());
                }
            }));
        });
        let mut watching = self.watching();
        let state = state_of(signal.as_ref());
        let whole = state.is_whole();
        if tell(state) && !whole {
            watching.tellers.push(tell);
        }
    }

    /// Tells everybody, when it grew by a part of what a map of it shows, or is whole.
    fn grew(&self, signal: &dyn SignalBackend) {
        let mut watching = self.watching();
        if watching.tellers.is_empty() {
            return;
        }
        let now = signal.progress();
        let whole = now.done >= now.total;
        if !whole && now.done.saturating_sub(watching.done) < now.total / PARTS as u64 {
            return;
        }
        let state = state_of(signal);
        watching.done = state.done;
        watching.tellers.retain(|tell| tell(state.clone()));
        if state.is_whole() {
            watching.tellers.clear();
        }
    }

    fn watching(&self) -> MutexGuard<'_, Watching> {
        self.watching.lock().unwrap_or_else(|e| e.into_inner())
    }
}

fn state_of(signal: &dyn SignalBackend) -> OverviewState {
    // The map after the count: it never shows less than what is said to be covered
    let progress = signal.progress();
    OverviewState { done: progress.done, total: progress.total, built: signal.built(PARTS) }
}
