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
        if queue.waiting.fetch_add(1, Ordering::SeqCst) >= max_queue {
            queue.waiting.fetch_sub(1, Ordering::SeqCst);
            return Err(ServeError::QueueFull(name.to_string()));
        }
        let acquired = Arc::clone(&queue.turn).acquire_owned().await;
        queue.waiting.fetch_sub(1, Ordering::SeqCst);
        let permit = acquired.map_err(|_| ServeError::ShuttingDown)?;
        Ok(Turn { _permit: permit })
    }

    pub fn waiting(&self) -> u32 {
        let queues = self.queues.lock().unwrap_or_else(PoisonError::into_inner);
        queues
            .values()
            .map(|queue| queue.waiting.load(Ordering::SeqCst))
            .sum()
    }
}
