//! One line that stays alive while a request waits for its first piece of
//! answer (TCH-7): a spinner, what is happening and the seconds so far,
//! erased before the answer is written.

use std::io::{self, Write};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

const FRAMES: [&str; 10] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];
const FRAME_INTERVAL: Duration = Duration::from_millis(80);
const ERASE_LINE: &str = "\r\x1b[2K";
const HIDE_CURSOR: &str = "\x1b[?25l";
const SHOW_CURSOR: &str = "\x1b[?25h";

struct Shared<W> {
    out: W,
    active: bool,
    /// The first write the drawing thread could not make; `stop` reports it.
    failure: Option<io::Error>,
}

/// A live line drawn by its own thread. The writer is shared under a lock,
/// and `stop` takes that lock, so after `stop` returns the thread never
/// writes again and the caller owns the line.
pub struct LiveLine<W: Write + Send + 'static> {
    shared: Arc<Mutex<Shared<W>>>,
}

impl<W: Write + Send + 'static> LiveLine<W> {
    /// A line that starts `indent` columns in.
    pub fn start(out: W, label: &'static str, indent: usize) -> io::Result<Self> {
        let shared = Arc::new(Mutex::new(Shared {
            out,
            active: true,
            failure: None,
        }));
        let drawing = Arc::clone(&shared);
        let started = Instant::now();
        std::thread::Builder::new()
            .name("anet-live-line".to_string())
            .spawn(move || draw_until_stopped(&drawing, label, indent, started))?;
        Ok(Self { shared })
    }

    /// Erases the line and shows the cursor again; nothing happens the
    /// second time.
    pub fn stop(&self) -> io::Result<()> {
        let mut shared = self.shared.lock().unwrap_or_else(PoisonError::into_inner);
        if !shared.active {
            return Ok(());
        }
        shared.active = false;
        if let Some(failure) = shared.failure.take() {
            return Err(failure);
        }
        write!(shared.out, "{ERASE_LINE}{SHOW_CURSOR}")?;
        shared.out.flush()
    }
}

impl<W: Write + Send + 'static> Drop for LiveLine<W> {
    /// A line left behind by an early return is still erased, so the
    /// cursor is never left hidden; the error has nowhere to go here.
    fn drop(&mut self) {
        let _ = self.stop();
    }
}

fn draw_until_stopped<W: Write>(
    shared: &Mutex<Shared<W>>,
    label: &str,
    indent: usize,
    started: Instant,
) {
    let margin = " ".repeat(indent);
    for frame in FRAMES.iter().cycle() {
        {
            let mut shared = shared.lock().unwrap_or_else(PoisonError::into_inner);
            if !shared.active || shared.failure.is_some() {
                return;
            }
            let seconds = started.elapsed().as_secs();
            let drawn = write!(
                shared.out,
                "{ERASE_LINE}{HIDE_CURSOR}{margin}{frame} \x1b[1m{label}\x1b[0m \x1b[2m({seconds}s · Ctrl-C to stop)\x1b[0m"
            )
            .and_then(|()| shared.out.flush());
            if let Err(error) = drawn {
                shared.failure = Some(error);
                return;
            }
        }
        std::thread::sleep(FRAME_INTERVAL);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Default)]
    struct Captured(Arc<Mutex<Vec<u8>>>);

    impl Write for Captured {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(bytes);
            Ok(bytes.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    impl Captured {
        fn text(&self) -> String {
            String::from_utf8(self.0.lock().unwrap().clone()).unwrap()
        }
    }

    #[test]
    fn it_draws_while_active_erases_itself_on_stop_and_writes_nothing_after() {
        let captured = Captured::default();
        let line = LiveLine::start(captured.clone(), "Working", 4).unwrap();
        std::thread::sleep(Duration::from_millis(250));
        line.stop().unwrap();
        let shown = captured.text();
        assert!(shown.contains(
            "\r\x1b[2K\x1b[?25l    ⠋ \x1b[1mWorking\x1b[0m \x1b[2m(0s · Ctrl-C to stop)"
        ));
        assert!(shown.contains(FRAMES[1]), "more than one frame: {shown:?}");
        assert!(shown.ends_with(&format!("{ERASE_LINE}{SHOW_CURSOR}")));

        let length = shown.len();
        std::thread::sleep(Duration::from_millis(200));
        line.stop().unwrap();
        drop(line);
        assert_eq!(captured.text().len(), length, "nothing after stop");
    }

    #[test]
    fn a_line_dropped_without_stop_still_erases_itself() {
        let captured = Captured::default();
        drop(LiveLine::start(captured.clone(), "Working", 0).unwrap());
        assert!(captured.text().ends_with(SHOW_CURSOR));
    }

    struct Refusing;

    impl Write for Refusing {
        fn write(&mut self, _: &[u8]) -> io::Result<usize> {
            Err(io::Error::from(io::ErrorKind::BrokenPipe))
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn a_failed_draw_is_reported_by_stop() {
        let line = LiveLine::start(Refusing, "Working", 0).unwrap();
        std::thread::sleep(Duration::from_millis(50));
        let error = line.stop().unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::BrokenPipe);
    }
}
