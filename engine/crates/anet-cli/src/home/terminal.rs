//! Taking the terminal for the screen and giving it back (specs/0199,
//! TSC-1, TSC-18): the alternate screen, the keys one at a time, and the
//! mode it was found in restored however the screen ends, a panic included.

use super::state::{Event, Key, State};
use super::view::{self, Paint};
use crossterm::cursor::{Hide, Show};
use crossterm::event::{self, KeyCode, KeyEventKind, KeyModifiers};
use crossterm::execute;
use crossterm::terminal::{
    EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode,
};
use ratatui_core::buffer::Buffer;
use ratatui_core::layout::Rect;
use ratatui_core::terminal::Terminal;
use ratatui_crossterm::CrosstermBackend;
use std::io::{self, Stdout};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;
use tokio::sync::mpsc::UnboundedSender;

/// How long the key reader waits for a key before it looks whether it was
/// told to stop or to let another reader have the keys.
const KEY_WAIT: Duration = Duration::from_millis(100);

/// The terminal while the screen holds it.
pub struct Screen {
    terminal: Terminal<CrosstermBackend<Stdout>>,
    held: bool,
    /// The frame that stands on the terminal.
    shown: Option<Buffer>,
}

/// Leaves the alternate screen, shows the cursor and ends the raw mode.
/// Each step is tried whatever the one before did, since this also runs
/// from a panic and from a signal.
fn give_back() -> io::Result<()> {
    let left = execute!(io::stdout(), LeaveAlternateScreen, Show);
    let cooked = disable_raw_mode();
    left.and(cooked)
}

impl Screen {
    /// Takes the terminal. From here a panic gives it back before its
    /// message is written (TSC-18).
    pub fn enter() -> io::Result<Self> {
        let earlier_hook = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |panic| {
            // The message below is the report; a terminal that cannot be
            // given back cannot be reported on it either.
            let _ = give_back();
            earlier_hook(panic);
        }));
        let terminal = Self::take()?;
        Ok(Self {
            terminal,
            held: true,
            shown: None,
        })
    }

    fn take() -> io::Result<Terminal<CrosstermBackend<Stdout>>> {
        enable_raw_mode()?;
        if let Err(error) = execute!(io::stdout(), EnterAlternateScreen, Hide) {
            disable_raw_mode()?;
            return Err(error);
        }
        Terminal::new(CrosstermBackend::new(io::stdout()))
    }

    pub fn size(&self) -> io::Result<(u16, u16)> {
        crossterm::terminal::size()
    }

    /// Draws the state. Where the frame is the one that stands on the
    /// terminal already, not a byte is written (TSC-5); otherwise only the
    /// cells that changed are.
    pub fn draw(&mut self, state: &State, paint: Paint) -> io::Result<()> {
        let mut frame = Buffer::empty(Rect::new(0, 0, state.columns, state.rows));
        view::draw(state, paint, &mut frame);
        if self.shown.as_ref() == Some(&frame) {
            return Ok(());
        }
        self.terminal
            .draw(|drawn| view::draw(state, paint, drawn.buffer_mut()))?;
        self.shown = Some(frame);
        Ok(())
    }

    /// Gives the terminal back for a while, as for a conversation on the
    /// main screen (TSC-10).
    pub fn leave(&mut self) -> io::Result<()> {
        if !self.held {
            return Ok(());
        }
        self.held = false;
        give_back()
    }

    /// Takes the terminal again after `leave`, with every cell drawn anew.
    pub fn enter_again(&mut self) -> io::Result<()> {
        self.terminal = Self::take()?;
        self.held = true;
        self.shown = None;
        Ok(())
    }
}

impl Drop for Screen {
    /// An early return still gives the terminal back; the error has nowhere
    /// to go from here.
    fn drop(&mut self) {
        let _ = self.leave();
    }
}

/// The keys and the resizes of the terminal, read on a thread of their own
/// and sent to the loop.
pub struct KeyReader {
    paused: Arc<AtomicBool>,
    stopped: Arc<AtomicBool>,
}

impl KeyReader {
    pub fn start(events: UnboundedSender<Event>) -> io::Result<Self> {
        let paused = Arc::new(AtomicBool::new(false));
        let stopped = Arc::new(AtomicBool::new(false));
        let (is_paused, is_stopped) = (Arc::clone(&paused), Arc::clone(&stopped));
        std::thread::Builder::new()
            .name("anet-screen-keys".to_string())
            .spawn(move || {
                while !is_stopped.load(Ordering::SeqCst) {
                    if is_paused.load(Ordering::SeqCst) {
                        std::thread::sleep(KEY_WAIT);
                        continue;
                    }
                    let read = match event::poll(KEY_WAIT) {
                        Ok(true) => event::read(),
                        Ok(false) => continue,
                        Err(error) => Err(error),
                    };
                    let event = match read {
                        Ok(event::Event::Key(key)) if key.kind == KeyEventKind::Press => {
                            key_of(key.code, key.modifiers).map(Event::Key)
                        }
                        Ok(event::Event::Resize(columns, rows)) => {
                            Some(Event::Resized { columns, rows })
                        }
                        Ok(_) => None,
                        // The terminal is gone: the loop is told to leave.
                        Err(_) => Some(Event::Key(Key::Interrupt)),
                    };
                    if let Some(event) = event
                        && events.send(event).is_err()
                    {
                        return;
                    }
                }
            })?;
        Ok(Self { paused, stopped })
    }

    /// Lets another reader have the keys, as the conversation does.
    pub fn pause(&self) {
        self.paused.store(true, Ordering::SeqCst);
        // The thread is at most one wait into a read it began before.
        std::thread::sleep(KEY_WAIT * 2);
    }

    pub fn resume(&self) {
        self.paused.store(false, Ordering::SeqCst);
    }
}

impl Drop for KeyReader {
    fn drop(&mut self) {
        self.stopped.store(true, Ordering::SeqCst);
    }
}

fn key_of(code: KeyCode, modifiers: KeyModifiers) -> Option<Key> {
    Some(match code {
        KeyCode::Char('c') if modifiers.contains(KeyModifiers::CONTROL) => Key::Interrupt,
        KeyCode::Char(_) if modifiers.intersects(KeyModifiers::CONTROL | KeyModifiers::ALT) => {
            return None;
        }
        KeyCode::Char(character) => Key::Character(character),
        KeyCode::Enter => Key::Enter,
        KeyCode::Esc => Key::Escape,
        KeyCode::Up => Key::Up,
        KeyCode::Down => Key::Down,
        KeyCode::PageUp => Key::PageUp,
        KeyCode::PageDown => Key::PageDown,
        KeyCode::Tab => Key::Tab,
        KeyCode::Backspace => Key::Backspace,
        _ => return None,
    })
}
