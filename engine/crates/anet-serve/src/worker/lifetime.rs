//! When the worker may take work and when it may exit (specs/0028, WRK-8).
//! One state moves only forward: awaiting the service, serving, draining,
//! stopped. Work is admitted only while serving, and the worker is stopped
//! only once the last piece of admitted work has let go of its model.

use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::time::Instant;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum LifetimeState {
    AwaitingService,
    Serving,
    Draining,
    Stopped,
}

#[derive(Debug)]
struct Progress {
    state: LifetimeState,
    admitted_work: usize,
}

#[derive(Debug)]
struct Shared {
    progress: Mutex<Progress>,
    changed: Condvar,
}

#[derive(Clone, Debug)]
pub struct WorkerLifetime {
    shared: Arc<Shared>,
}

/// One piece of admitted work. The lifetime cannot reach `Stopped` while
/// any is held.
#[derive(Debug)]
pub struct WorkGuard {
    shared: Arc<Shared>,
}

impl Default for WorkerLifetime {
    fn default() -> Self {
        Self::new()
    }
}

impl WorkerLifetime {
    pub fn new() -> Self {
        Self {
            shared: Arc::new(Shared {
                progress: Mutex::new(Progress {
                    state: LifetimeState::AwaitingService,
                    admitted_work: 0,
                }),
                changed: Condvar::new(),
            }),
        }
    }

    pub fn state(&self) -> LifetimeState {
        self.shared.lock().state
    }

    /// The service attached. Returns whether the worker now serves; it does
    /// not once draining has begun.
    pub fn attach(&self) -> bool {
        let mut progress = self.shared.lock();
        if progress.state != LifetimeState::AwaitingService {
            return false;
        }
        progress.state = LifetimeState::Serving;
        self.shared.changed.notify_all();
        true
    }

    pub fn admit(&self) -> Option<WorkGuard> {
        let mut progress = self.shared.lock();
        if progress.state != LifetimeState::Serving {
            return None;
        }
        progress.admitted_work += 1;
        Some(WorkGuard {
            shared: Arc::clone(&self.shared),
        })
    }

    /// No more work is admitted from here on; the lifetime stops at once
    /// when none is held, and otherwise when the last guard drops.
    pub fn begin_draining(&self) {
        let mut progress = self.shared.lock();
        if progress.state >= LifetimeState::Draining {
            return;
        }
        progress.state = if progress.admitted_work == 0 {
            LifetimeState::Stopped
        } else {
            LifetimeState::Draining
        };
        self.shared.changed.notify_all();
    }

    /// Whether the lifetime stopped by `deadline`.
    pub fn wait_until_stopped(&self, deadline: Instant) -> bool {
        let mut progress = self.shared.lock();
        loop {
            if progress.state == LifetimeState::Stopped {
                return true;
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return false;
            }
            progress = self
                .shared
                .changed
                .wait_timeout(progress, remaining)
                .unwrap_or_else(PoisonError::into_inner)
                .0;
        }
    }
}

impl Shared {
    fn lock(&self) -> std::sync::MutexGuard<'_, Progress> {
        self.progress.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl Drop for WorkGuard {
    fn drop(&mut self) {
        let mut progress = self.shared.lock();
        progress.admitted_work -= 1;
        if progress.state == LifetimeState::Draining && progress.admitted_work == 0 {
            progress.state = LifetimeState::Stopped;
            self.shared.changed.notify_all();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn work_is_admitted_only_while_serving() {
        let lifetime = WorkerLifetime::new();
        assert_eq!(lifetime.state(), LifetimeState::AwaitingService);
        assert!(lifetime.admit().is_none());
        assert!(lifetime.attach());
        assert!(!lifetime.attach());
        let guard = lifetime.admit().expect("serving admits work");
        lifetime.begin_draining();
        assert_eq!(lifetime.state(), LifetimeState::Draining);
        assert!(lifetime.admit().is_none());
        assert!(!lifetime.wait_until_stopped(Instant::now() + Duration::from_millis(20)));
        drop(guard);
        assert_eq!(lifetime.state(), LifetimeState::Stopped);
        assert!(lifetime.wait_until_stopped(Instant::now()));
        assert!(lifetime.admit().is_none());
    }

    #[test]
    fn draining_with_no_work_stops_at_once_and_nothing_moves_it_back() {
        let unattached = WorkerLifetime::new();
        unattached.begin_draining();
        assert_eq!(unattached.state(), LifetimeState::Stopped);
        assert!(!unattached.attach());
        assert_eq!(unattached.state(), LifetimeState::Stopped);

        let idle = WorkerLifetime::new();
        assert!(idle.attach());
        idle.begin_draining();
        idle.begin_draining();
        assert_eq!(idle.state(), LifetimeState::Stopped);
    }

    #[test]
    fn the_last_guard_dropped_on_another_thread_wakes_the_waiter() {
        let lifetime = WorkerLifetime::new();
        assert!(lifetime.attach());
        let first = lifetime.admit().unwrap();
        let second = lifetime.admit().unwrap();
        lifetime.begin_draining();
        let dropper = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(30));
            drop(first);
            std::thread::sleep(Duration::from_millis(30));
            drop(second);
        });
        assert!(lifetime.wait_until_stopped(Instant::now() + Duration::from_secs(5)));
        dropper.join().unwrap();
    }
}
