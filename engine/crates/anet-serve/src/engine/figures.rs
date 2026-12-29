//! Measures the stored models that a listing or the service's start asks for
//! (specs/0191, MSR-9, MSR-11 and MSR-12). There is one queue for everyone,
//! so that listings that come one after another start nothing twice and leave
//! nothing behind. A model waits here while the engine's memory has no room
//! to measure it.

use super::listing::{ListedBundle, Lister};
use anet_explain::measure;
use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

const MOST_AT_ONCE: usize = 4;
const LOOK_FOR_ROOM_EVERY: Duration = Duration::from_secs(30);

#[derive(Default)]
struct State {
    waiting: VecDeque<ListedBundle>,
    under_way: Vec<ListedBundle>,
    without_room: Vec<ListedBundle>,
    threads: usize,
    /// Whether a thread waits for room for those without.
    waits_for_room: bool,
}

impl State {
    fn is_expected(&self, model: &ListedBundle) -> bool {
        self.waiting
            .iter()
            .chain(&self.under_way)
            .any(|other| other.takes_the_same(model))
    }

    fn has(&self, model: &ListedBundle) -> bool {
        self.is_expected(model)
            || self
                .without_room
                .iter()
                .any(|other| other.takes_the_same(model))
    }
}

#[derive(Default)]
pub(super) struct FiguresQueue {
    state: Mutex<State>,
    has_changed: Condvar,
}

/// One of the queue's threads, which is counted until it ends.
struct Working<'queue> {
    queue: &'queue FiguresQueue,
    model: Option<ListedBundle>,
}

impl Working<'_> {
    fn next(&mut self) -> Option<ListedBundle> {
        let mut state = self.queue.lock();
        self.model = state.waiting.pop_front();
        state.under_way.extend(self.model.clone());
        self.model.clone()
    }

    fn done(&mut self, lacks_room: bool) {
        let Some(model) = self.model.take() else {
            return;
        };
        let mut state = self.queue.lock();
        state
            .under_way
            .retain(|other| !other.takes_the_same(&model));
        if lacks_room {
            state.without_room.push(model);
        }
        drop(state);
        self.queue.has_changed.notify_all();
    }
}

impl Drop for Working<'_> {
    fn drop(&mut self) {
        self.done(false);
        self.queue.lock().threads -= 1;
    }
}

impl FiguresQueue {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Has `models` measured. It does not wait.
    pub(super) fn ask(self: &Arc<Self>, lister: Lister, models: Vec<ListedBundle>) {
        let mut state = self.lock();
        for model in models {
            if !state.has(&model) {
                state.waiting.push_back(model);
            }
        }
        while state.threads < MOST_AT_ONCE.min(state.waiting.len()) {
            state.threads += 1;
            let queue = Arc::clone(self);
            std::thread::spawn(move || queue.work(lister));
        }
    }

    /// Waits until `models` were measured or could not be, at most for
    /// `patience`. One that lacks room is not waited for.
    pub(super) fn wait_for(&self, models: &[ListedBundle], patience: Duration) {
        let until = Instant::now() + patience;
        let mut state = self.lock();
        while models.iter().any(|model| state.is_expected(model)) {
            let left = until.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return;
            }
            state = self
                .has_changed
                .wait_timeout(state, left)
                .unwrap_or_else(PoisonError::into_inner)
                .0;
        }
    }

    fn work(&self, lister: Lister) {
        let mut working = Working {
            queue: self,
            model: None,
        };
        while let Some(model) = working.next() {
            // The figures are kept with the measurements, where the next
            // listing finds them, and so is why there are none.
            let lacking = lister
                .info(&model)
                .err()
                .and_then(|refusal| refusal.lacks_room_to_measure());
            working.done(lacking.is_some());
            if let Some(bytes) = lacking {
                self.try_again_with_room(bytes);
            }
        }
    }

    /// Waits for every model that lacks room, unless another thread does.
    /// One that waits does not count as one that measures.
    fn try_again_with_room(&self, bytes: u64) {
        {
            let mut state = self.lock();
            if state.waits_for_room {
                return;
            }
            state.waits_for_room = true;
            state.threads -= 1;
        }
        while !measure::wait_for_room(bytes, LOOK_FOR_ROOM_EVERY) {}
        let mut guard = self.lock();
        let state = &mut *guard;
        state.threads += 1;
        state.waits_for_room = false;
        state.waiting.extend(state.without_room.drain(..));
    }
}
