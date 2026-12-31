//! What the terminal behind stdout or stderr can show: escapes or plain
//! text (TCH-4, TCH-5), and how many columns stdout has (TCH-3).

use std::borrow::Cow;
use std::ffi::OsStr;
use std::io::IsTerminal;

/// How text reaches stdout or stderr.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Output {
    /// stdout is a terminal, so control characters in a reply are dropped
    /// (TCH-9) even when escapes are off.
    pub terminal: bool,
    /// Bold, dim, the live line and erasing lines are allowed.
    pub styled: bool,
}

impl Output {
    /// The output of this process, with the Windows console switched to
    /// escape sequences when styling is allowed.
    pub fn of_stdout() -> Self {
        Self::of(std::io::stdout().is_terminal(), platform::Stream::Output)
    }

    /// stderr, where download progress is drawn (TCH-25).
    pub fn of_stderr() -> Self {
        Self::of(std::io::stderr().is_terminal(), platform::Stream::Error)
    }

    fn of(terminal: bool, stream: platform::Stream) -> Self {
        let allowed = styling_allowed(
            terminal,
            std::env::var_os("NO_COLOR").as_deref(),
            std::env::var_os("TERM").as_deref(),
        );
        Self {
            terminal,
            styled: allowed && platform::enable_escape_sequences(stream),
        }
    }
}

/// How the one accent colour of the screen and the chat is drawn (specs/0199,
/// TSC-6).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Accent {
    /// Colour 166 of the 256 that terminals share.
    Orange,
    /// A terminal that does not announce 256 colours: bold, in its own text
    /// colour.
    Bold,
}

impl Accent {
    /// The escape that turns the accent on over plain text.
    pub fn escape(self) -> &'static str {
        match self {
            Self::Orange => "\x1b[38;5;166m",
            Self::Bold => "\x1b[1m",
        }
    }

    pub fn of_environment() -> Self {
        accent_for(
            std::env::var_os("COLORTERM").as_deref(),
            std::env::var_os("TERM").as_deref(),
        )
    }
}

/// A terminal announces 256 colours in `TERM` ("xterm-256color",
/// "xterm-direct") or by setting `COLORTERM`.
pub fn accent_for(colorterm: Option<&OsStr>, term: Option<&OsStr>) -> Accent {
    let announced_by_term = term
        .and_then(OsStr::to_str)
        .is_some_and(|term| term.contains("256color") || term.contains("direct"));
    if announced_by_term || colorterm.is_some_and(|value| !value.is_empty()) {
        Accent::Orange
    } else {
        Accent::Bold
    }
}

/// No escapes for a pipe or a file, under `NO_COLOR` (any non-empty value,
/// per no-color.org) or on a `dumb` terminal.
pub fn styling_allowed(terminal: bool, no_color: Option<&OsStr>, term: Option<&OsStr>) -> bool {
    if !terminal {
        return false;
    }
    if no_color.is_some_and(|value| !value.is_empty()) {
        return false;
    }
    term != Some(OsStr::new("dumb"))
}

/// `text` without the characters that steer a terminal instead of showing:
/// every C0 control but newline and tab, DEL, and the C1 controls, which
/// some terminals read as the start of an escape sequence (TCH-9).
pub fn printable(text: &str) -> Cow<'_, str> {
    if !text.chars().any(steers_the_terminal) {
        return Cow::Borrowed(text);
    }
    Cow::Owned(
        text.chars()
            .filter(|character| !steers_the_terminal(*character))
            .collect(),
    )
}

fn steers_the_terminal(character: char) -> bool {
    match character {
        '\n' | '\t' => false,
        '\u{0}'..='\u{1f}' | '\u{7f}'..='\u{9f}' => true,
        _ => false,
    }
}

/// The width of the terminal behind stdout; `None` for a pipe, a file or a
/// terminal that reports no size.
pub fn stdout_columns() -> Option<usize> {
    stdout_size().map(|size| size.columns)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TerminalSize {
    pub columns: usize,
    pub rows: usize,
}

/// `None` as for [`stdout_columns`].
pub fn stdout_size() -> Option<TerminalSize> {
    platform::stdout_size().filter(|size| size.columns > 0)
}

/// Forgets what was typed and not read yet, so that it cannot answer a
/// question that was not on the screen then.
pub fn forget_typed_ahead() -> std::io::Result<()> {
    platform::forget_typed_ahead()
}

#[cfg(unix)]
mod platform {
    pub enum Stream {
        Output,
        Error,
    }

    pub fn enable_escape_sequences(_stream: Stream) -> bool {
        true
    }

    pub fn stdout_size() -> Option<super::TerminalSize> {
        let size = rustix::termios::tcgetwinsize(std::io::stdout()).ok()?;
        Some(super::TerminalSize {
            columns: usize::from(size.ws_col),
            rows: usize::from(size.ws_row),
        })
    }

    pub fn forget_typed_ahead() -> std::io::Result<()> {
        rustix::termios::tcflush(std::io::stdin(), rustix::termios::QueueSelector::IFlush)?;
        Ok(())
    }
}

#[cfg(windows)]
mod platform {
    use windows_sys::Win32::Foundation::{HANDLE, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::Console::{
        CONSOLE_SCREEN_BUFFER_INFO, ENABLE_VIRTUAL_TERMINAL_PROCESSING, FlushConsoleInputBuffer,
        GetConsoleMode, GetConsoleScreenBufferInfo, GetStdHandle, STD_ERROR_HANDLE,
        STD_INPUT_HANDLE, STD_OUTPUT_HANDLE, SetConsoleMode,
    };

    pub enum Stream {
        Output,
        Error,
    }

    /// The console host draws escapes only with virtual terminal processing
    /// on; Windows Terminal has it on already (TCH-5).
    pub fn enable_escape_sequences(stream: Stream) -> bool {
        let which = match stream {
            Stream::Output => STD_OUTPUT_HANDLE,
            Stream::Error => STD_ERROR_HANDLE,
        };
        let handle: HANDLE = unsafe { GetStdHandle(which) };
        if handle.is_null() || handle == INVALID_HANDLE_VALUE {
            return false;
        }
        let mut mode = 0;
        if unsafe { GetConsoleMode(handle, &mut mode) } == 0 {
            return false;
        }
        if mode & ENABLE_VIRTUAL_TERMINAL_PROCESSING != 0 {
            return true;
        }
        let switched_on =
            unsafe { SetConsoleMode(handle, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING) };
        switched_on != 0
    }

    pub fn forget_typed_ahead() -> std::io::Result<()> {
        let handle = unsafe { GetStdHandle(STD_INPUT_HANDLE) };
        if unsafe { FlushConsoleInputBuffer(handle) } == 0 {
            return Err(std::io::Error::last_os_error());
        }
        Ok(())
    }

    pub fn stdout_size() -> Option<super::TerminalSize> {
        let handle = unsafe { GetStdHandle(STD_OUTPUT_HANDLE) };
        if handle.is_null() || handle == INVALID_HANDLE_VALUE {
            return None;
        }
        let mut info: CONSOLE_SCREEN_BUFFER_INFO = unsafe { std::mem::zeroed() };
        if unsafe { GetConsoleScreenBufferInfo(handle, &mut info) } == 0 {
            return None;
        }
        let width = i32::from(info.srWindow.Right) - i32::from(info.srWindow.Left) + 1;
        let height = i32::from(info.srWindow.Bottom) - i32::from(info.srWindow.Top) + 1;
        Some(super::TerminalSize {
            columns: usize::try_from(width).ok()?,
            rows: usize::try_from(height).ok()?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn escapes_only_on_a_terminal_without_no_color_or_a_dumb_term() {
        assert!(styling_allowed(true, None, None));
        assert!(styling_allowed(
            true,
            None,
            Some(OsStr::new("xterm-256color"))
        ));
        assert!(!styling_allowed(false, None, None));
        assert!(!styling_allowed(true, Some(OsStr::new("1")), None));
        assert!(!styling_allowed(true, None, Some(OsStr::new("dumb"))));
        assert!(
            styling_allowed(true, Some(OsStr::new("")), None),
            "an empty NO_COLOR asks for nothing"
        );
    }

    #[test]
    fn the_accent_is_orange_only_where_256_colours_are_announced() {
        let accent = |colorterm: Option<&str>, term: Option<&str>| {
            accent_for(colorterm.map(OsStr::new), term.map(OsStr::new))
        };
        assert_eq!(accent(None, Some("xterm-256color")), Accent::Orange);
        assert_eq!(accent(None, Some("tmux-256color")), Accent::Orange);
        assert_eq!(accent(None, Some("xterm-direct")), Accent::Orange);
        assert_eq!(accent(Some("truecolor"), Some("alacritty")), Accent::Orange);
        assert_eq!(accent(None, Some("xterm")), Accent::Bold);
        assert_eq!(accent(Some(""), Some("linux")), Accent::Bold);
        assert_eq!(accent(None, None), Accent::Bold);
    }

    #[test]
    fn printable_text_keeps_words_newlines_and_tabs_and_drops_what_steers() {
        assert!(matches!(printable("plain é 日本\n\tok"), Cow::Borrowed(_)));
        assert_eq!(
            printable("a\u{1b}[2Jb\u{1b}]0;title\u{7}c\rd\u{7f}e\u{9b}f\u{85}g"),
            "a[2Jb]0;titlecdefg"
        );
    }
}
