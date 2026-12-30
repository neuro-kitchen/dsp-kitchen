//! Whose view of a chain is made next: of those waiting, the one with the greatest order (what was
//! asked for last, when a caller scrolls). One that is cancelled leaves without having its turn.

use std::cmp::Reverse;
use std::collections::BTreeSet;
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::task::{Context, Wake, Waker};

use kitchen_client::Cancel;

/// Views of one chain made at a time: the device makes one, and one more may be read from tiles
/// that are there without waiting for it.
const AT_ONCE: usize = 2;

#[derive(Default)]
pub(crate) struct Turns {
    state: Mutex<State>,
    changed: Condvar,
}

#[derive(Default)]
struct State {
    at_work: usize,
    /// The order, then who came first.
    waiting: BTreeSet<(u64, Reverse<u64>)>,
    came: u64,
}

/// A view's turn, over when it is dropped.
pub(crate) struct Turn(Arc<Turns>);

impl Turns {
    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Waits for the turn of a view of `order`; `None` when `cancel` came first.
    pub(crate) fn take(self: &Arc<Self>, order: u64, cancel: &Cancel) -> Option<Turn> {
        let mut state = self.state();
        if cancel.is_cancelled() {
            return None;
        }
        if state.at_work < AT_ONCE && state.waiting.is_empty() {
            state.at_work += 1;
            return Some(Turn(self.clone()));
        }
        state.came += 1;
        let mine = (order, Reverse(state.came));
        state.waiting.insert(mine);
        drop(state);
        // A cancel wakes this thread: asked once, before it waits
        let waker = Waker::from(self.clone());
        let mut stopped = std::pin::pin!(cancel.cancelled());
        let _ = stopped.as_mut().poll(&mut Context::from_waker(&waker));
        let mut state = self.state();
        loop {
            let turn = state.at_work < AT_ONCE && state.waiting.last() == Some(&mine);
            if turn || cancel.is_cancelled() {
                state.waiting.remove(&mine);
                let given = turn && !cancel.is_cancelled();
                state.at_work += usize::from(given);
                drop(state);
                // Another one is the next now
                self.changed.notify_all();
                return given.then(|| Turn(self.clone()));
            }
            state = self.changed.wait(state).unwrap_or_else(|e| e.into_inner());
        }
    }
}

impl Drop for Turn {
    fn drop(&mut self) {
        self.0.state().at_work -= 1;
        self.0.changed.notify_all();
    }
}

impl Wake for Turns {
    fn wake(self: Arc<Self>) {
        // With the lock: whoever looked at its flag just before is waiting by now
        drop(self.state());
        self.changed.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc::channel;
    use std::time::Duration;

    #[test]
    fn the_newest_goes_first_and_a_cancelled_one_leaves() {
        let turns: Arc<Turns> = Arc::default();
        let held: Vec<Turn> = (0..AT_ONCE).map(|_| turns.take(0, &Cancel::default()).unwrap()).collect();
        let (told, went) = channel();
        let cancels: Vec<Cancel> = (0..3).map(|_| Cancel::default()).collect();
        let threads: Vec<_> = (0..3u64)
            .map(|order| {
                let (turns, told, cancel) = (turns.clone(), told.clone(), cancels[order as usize].clone());
                std::thread::spawn(move || {
                    let turn = turns.take(order, &cancel);
                    told.send((order, turn.is_some())).unwrap();
                    drop(turn);
                })
            })
            .collect();
        while turns.state().waiting.len() < 3 {
            std::thread::sleep(Duration::from_millis(1));
        }
        cancels[1].cancel();
        assert_eq!(went.recv_timeout(Duration::from_secs(10)).unwrap(), (1, false), "it waits no longer");
        let mut held = held.into_iter();
        drop(held.next());
        assert_eq!(went.recv_timeout(Duration::from_secs(10)).unwrap(), (2, true), "the newest");
        assert_eq!(went.recv_timeout(Duration::from_secs(10)).unwrap(), (0, true));
        threads.into_iter().for_each(|t| t.join().unwrap());
        drop(held);
        assert_eq!(turns.state().at_work, 0);
    }
}
