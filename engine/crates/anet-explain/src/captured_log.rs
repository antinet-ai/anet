//! The diagnostic log of what a test does, as text.

use std::io::Write;
use std::sync::{Arc, LazyLock, Mutex, PoisonError};

use tracing::Dispatch;

#[derive(Clone, Default)]
struct Captured(Arc<Mutex<Vec<u8>>>);

impl Write for Captured {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// While a process has one listener only, a log line that a thread without it
/// reaches first is taken for one nobody listens to, and the listener never
/// gets it either. This second listener, which throws its lines away, stays
/// for good, so tests that run beside each other do not silence one another
/// once it is there.
static SECOND_LISTENER: LazyLock<Dispatch> = LazyLock::new(|| {
    Dispatch::new(
        tracing_subscriber::fmt()
            .with_max_level(tracing::Level::INFO)
            .with_writer(std::io::sink)
            .finish(),
    )
});

/// What `act` logs on this thread, at the level a site logs by default.
pub(crate) fn log_while(act: impl FnOnce()) -> String {
    LazyLock::force(&SECOND_LISTENER);
    let captured = Captured::default();
    let writer = captured.clone();
    let subscriber = tracing_subscriber::fmt()
        .with_max_level(tracing::Level::INFO)
        .with_ansi(false)
        .with_writer(move || writer.clone())
        .finish();
    tracing::subscriber::with_default(subscriber, act);
    let bytes = captured
        .0
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .clone();
    String::from_utf8(bytes).expect("the log is text")
}

#[test]
fn a_line_another_thread_reached_first_is_captured() {
    fn log_a_line() {
        tracing::info!("the line of both threads");
    }
    let log = log_while(|| {
        std::thread::spawn(log_a_line)
            .join()
            .expect("the thread ends");
        log_a_line();
    });
    assert_eq!(log.matches("the line of both threads").count(), 1);
}
