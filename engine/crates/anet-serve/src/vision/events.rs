use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use tokio::sync::mpsc;

const STREAM_QUEUE: usize = 64;

pub(crate) const MAX_STREAMS: usize = 64;

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct StreamEnd {
    pub code: &'static str,
    pub message: String,
}

struct Subscriber {
    sender: mpsc::Sender<Arc<str>>,
    end: Arc<Mutex<Option<StreamEnd>>>,
}

#[derive(Default)]
pub(crate) struct EventHub {
    subscribers: Mutex<Vec<Subscriber>>,
}

pub(crate) struct EventStream {
    pub receiver: mpsc::Receiver<Arc<str>>,
    pub end: Arc<Mutex<Option<StreamEnd>>>,
}

impl EventStream {
    pub(crate) fn end_reason(&self) -> Option<StreamEnd> {
        lock(&self.end).clone()
    }
}

impl EventHub {
    pub(crate) fn subscribe(&self) -> Option<EventStream> {
        let mut subscribers = lock(&self.subscribers);
        subscribers.retain(|subscriber| !subscriber.sender.is_closed());
        if subscribers.len() >= MAX_STREAMS {
            return None;
        }
        let (sender, receiver) = mpsc::channel(STREAM_QUEUE);
        let end = Arc::new(Mutex::new(None));
        subscribers.push(Subscriber {
            sender,
            end: Arc::clone(&end),
        });
        Some(EventStream { receiver, end })
    }

    /// An event the worker sent, parsed; none when it is over its bound and
    /// dropped. Text that is not JSON breaks the protocol.
    pub(crate) fn parse(bytes: &[u8], bound: u64) -> Result<Option<serde_json::Value>, String> {
        if bytes.len() as u64 > bound {
            tracing::warn!(
                bytes = bytes.len(),
                bound,
                "a vision event over its bound was dropped"
            );
            return Ok(None);
        }
        serde_json::from_slice(bytes)
            .map(Some)
            .map_err(|error| format!("an event that is not JSON: {error}"))
    }

    /// Writes an event the service has parsed, and possibly amended, to
    /// every stream.
    pub(crate) fn publish_value(&self, value: &serde_json::Value) -> Result<(), String> {
        let text: Arc<str> = serde_json::to_string(value)
            .map_err(|error| format!("an event that cannot be written again: {error}"))?
            .into();
        lock(&self.subscribers).retain(|subscriber| {
            match subscriber.sender.try_send(Arc::clone(&text)) {
                Ok(()) => true,
                Err(mpsc::error::TrySendError::Full(_)) => {
                    *lock(&subscriber.end) = Some(StreamEnd {
                        code: "stream_behind",
                        message: format!(
                            "the stream fell {STREAM_QUEUE} events behind and was ended"
                        ),
                    });
                    false
                }
                Err(mpsc::error::TrySendError::Closed(_)) => false,
            }
        });
        Ok(())
    }

    pub(crate) fn close_all(&self, code: &'static str, message: &str) {
        let subscribers: Vec<Subscriber> = lock(&self.subscribers).drain(..).collect();
        for subscriber in subscribers {
            let mut end = lock(&subscriber.end);
            if end.is_none() {
                *end = Some(StreamEnd {
                    code,
                    message: message.to_string(),
                });
            }
        }
    }

    #[cfg(test)]
    fn stream_count(&self) -> usize {
        lock(&self.subscribers).len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn publish(hub: &EventHub, bytes: &[u8], bound: u64) -> Result<(), String> {
        match EventHub::parse(bytes, bound)? {
            Some(value) => hub.publish_value(&value),
            None => Ok(()),
        }
    }

    #[test]
    fn a_stream_that_falls_behind_is_ended_alone() {
        let hub = EventHub::default();
        let mut reading = hub.subscribe().unwrap();
        let stalled = hub.subscribe().unwrap();
        for index in 0..STREAM_QUEUE + 1 {
            publish(&hub, format!("{{\"index\":{index}}}").as_bytes(), 1 << 16).unwrap();
            assert_eq!(
                reading.receiver.try_recv().unwrap().as_ref(),
                format!("{{\"index\":{index}}}")
            );
        }
        assert_eq!(hub.stream_count(), 1);
        assert_eq!(stalled.end_reason().unwrap().code, "stream_behind");
        assert!(reading.end_reason().is_none());
    }

    #[test]
    fn events_are_written_again_as_one_line() {
        let hub = EventHub::default();
        let mut stream = hub.subscribe().unwrap();
        publish(&hub, b"{\n\"a\": \"x\\ny\",\r\n\"b\": [1,\n2]}", 1 << 16).unwrap();
        let text = stream.receiver.try_recv().unwrap();
        assert!(!text.contains('\n') && !text.contains('\r'), "{text}");
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&text).unwrap(),
            serde_json::json!({"a": "x\ny", "b": [1, 2]})
        );
        assert!(publish(&hub, b"not json", 1 << 16).is_err());
        publish(&hub, &[b' '; 100], 10).unwrap();
        assert!(stream.receiver.try_recv().is_err());
    }

    #[test]
    fn streams_are_bounded_and_closed_ones_free_their_place() {
        let hub = EventHub::default();
        let mut open: Vec<EventStream> =
            (0..MAX_STREAMS).map(|_| hub.subscribe().unwrap()).collect();
        assert!(hub.subscribe().is_none());
        drop(open.pop());
        assert!(hub.subscribe().is_some());
    }

    #[test]
    fn closing_ends_every_stream_with_its_reason() {
        let hub = EventHub::default();
        let first = hub.subscribe().unwrap();
        let second = hub.subscribe().unwrap();
        hub.close_all("vision_worker_exited", "the worker closed its channel");
        for stream in [first, second] {
            let end = stream.end_reason().unwrap();
            assert_eq!(end.code, "vision_worker_exited");
            assert_eq!(end.message, "the worker closed its channel");
        }
        assert_eq!(hub.stream_count(), 0);
    }
}
