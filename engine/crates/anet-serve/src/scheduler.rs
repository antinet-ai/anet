//! One request at a time per model, with a bounded FIFO queue behind it
//! (specs/0015, SRV-18), for the models an engine thread does not serve:
//! embedding, decision and typed models. A language model's requests are
//! ordered by its engine (specs/0063).

use crate::errors::ServeError;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

struct ModelQueue {
    turn: Arc<Semaphore>,
    waiting: AtomicU32,
}

/// Held for the whole of a generation; dropping it gives the next request
/// its turn.
pub struct Turn {
    _permit: OwnedSemaphorePermit,
}

/// One request's place among those waiting for a model's turn. The count
/// follows the wait itself: a handler whose client left is dropped while it
/// waits, and a count lowered only after the wait would keep that request
/// for ever (specs/0120, LCS-1).
struct CountedWait {
    queue: Arc<ModelQueue>,
    others_ahead: u32,
}

impl CountedWait {
    fn begin(queue: &Arc<ModelQueue>) -> Self {
        Self {
            queue: Arc::clone(queue),
            others_ahead: queue.waiting.fetch_add(1, Ordering::SeqCst),
        }
    }
}

impl Drop for CountedWait {
    fn drop(&mut self) {
        self.queue.waiting.fetch_sub(1, Ordering::SeqCst);
    }
}

#[derive(Default)]
pub struct ModelQueues {
    queues: Mutex<HashMap<String, Arc<ModelQueue>>>,
}

impl ModelQueues {
    fn queue(&self, name: &str) -> Arc<ModelQueue> {
        let mut queues = self.queues.lock().unwrap_or_else(PoisonError::into_inner);
        Arc::clone(queues.entry(name.to_string()).or_insert_with(|| {
            Arc::new(ModelQueue {
                turn: Arc::new(Semaphore::new(1)),
                waiting: AtomicU32::new(0),
            })
        }))
    }

    /// Waits for the model's turn, refusing when `max_queue` requests
    /// already wait for it.
    pub async fn turn(&self, name: &str, max_queue: u32) -> Result<Turn, ServeError> {
        let queue = self.queue(name);
        let waiting = CountedWait::begin(&queue);
        if waiting.others_ahead >= max_queue {
            return Err(ServeError::QueueFull(name.to_string()));
        }
        let acquired = Arc::clone(&queue.turn).acquire_owned().await;
        drop(waiting);
        let permit = acquired.map_err(|_| ServeError::ShuttingDown)?;
        Ok(Turn { _permit: permit })
    }

    /// Waits for a further turn of a request that has had one. Its place
    /// among those waiting is new, but it is not refused for a full queue,
    /// since what it has computed would be lost (specs/0180, CAR-11).
    pub async fn further_turn(&self, name: &str) -> Result<Turn, ServeError> {
        self.turn(name, u32::MAX).await
    }

    pub fn waiting(&self) -> u32 {
        let queues = self.queues.lock().unwrap_or_else(PoisonError::into_inner);
        queues
            .values()
            .map(|queue| queue.waiting.load(Ordering::SeqCst))
            .sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::future::Future;
    use std::pin::pin;
    use std::task::{Context, Poll, Waker};

    #[tokio::test]
    async fn a_wait_that_is_dropped_is_no_longer_counted() {
        let queues = ModelQueues::default();
        let max_queue = 2;
        let held = queues.turn("model", max_queue).await.unwrap();

        for _ in 0..max_queue {
            let mut wait = pin!(queues.turn("model", max_queue));
            let mut context = Context::from_waker(Waker::noop());
            assert!(matches!(wait.as_mut().poll(&mut context), Poll::Pending));
            assert_eq!(queues.waiting(), 1);
        }
        assert_eq!(queues.waiting(), 0);

        drop(held);
        assert!(queues.turn("model", max_queue).await.is_ok());
    }

    #[tokio::test]
    async fn a_full_queue_refuses_and_counts_only_those_waiting() {
        let queues = ModelQueues::default();
        let _held = queues.turn("model", 1).await.unwrap();
        let mut context = Context::from_waker(Waker::noop());

        let mut first = pin!(queues.turn("model", 1));
        assert!(matches!(first.as_mut().poll(&mut context), Poll::Pending));
        assert!(matches!(
            queues.turn("model", 1).await,
            Err(ServeError::QueueFull(_))
        ));
        assert_eq!(queues.waiting(), 1);
    }
}
