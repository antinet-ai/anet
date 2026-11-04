//! Reading a password from the terminal without echo, so it never lands
//! in a shell history or a screen recording.

use anet_trust::Password;
use std::io::{BufRead, Write};
use zeroize::Zeroizing;

#[derive(Debug, thiserror::Error)]
pub enum TerminalError {
    #[error("Could not {action} the terminal: {source}")]
    Io {
        action: &'static str,
        #[source]
        source: std::io::Error,
    },
    #[error("The two passwords typed do not match")]
    PasswordsDiffer,
}

pub fn read_password(prompt: &str) -> Result<Password, TerminalError> {
    let mut stderr = std::io::stderr();
    write!(stderr, "{prompt}: ")
        .and_then(|()| stderr.flush())
        .map_err(|source| TerminalError::Io {
            action: "write the prompt to",
            source,
        })?;
    let typed = read_line_without_echo()?;
    writeln!(stderr).map_err(|source| TerminalError::Io {
        action: "write to",
        source,
    })?;
    Ok(Password::new(typed.trim_end_matches(['\r', '\n'])))
}

/// A new password, typed twice.
pub fn read_new_password(prompt: &str) -> Result<Password, TerminalError> {
    let first = read_password(prompt)?;
    let second = read_password(&format!("{prompt} (again)"))?;
    if first != second {
        return Err(TerminalError::PasswordsDiffer);
    }
    Ok(first)
}

fn read_line_without_echo() -> Result<Zeroizing<String>, TerminalError> {
    let _echo_off = EchoOff::new()?;
    let mut line = Zeroizing::new(String::new());
    std::io::stdin()
        .lock()
        .read_line(&mut line)
        .map_err(|source| TerminalError::Io {
            action: "read from",
            source,
        })?;
    Ok(line)
}

#[cfg(unix)]
struct EchoOff {
    original: Option<rustix::termios::Termios>,
}

#[cfg(unix)]
impl EchoOff {
    /// Turns echo off for the duration; when stdin is not a terminal (a
    /// pipe in a test), there is nothing to turn off.
    fn new() -> Result<Self, TerminalError> {
        use rustix::termios::{LocalModes, OptionalActions, isatty, tcgetattr, tcsetattr};
        let stdin = std::io::stdin();
        if !isatty(&stdin) {
            return Ok(Self { original: None });
        }
        let original = tcgetattr(&stdin).map_err(|errno| TerminalError::Io {
            action: "read the mode of",
            source: std::io::Error::from(errno),
        })?;
        let mut quiet = original.clone();
        quiet.local_modes &= !LocalModes::ECHO;
        tcsetattr(&stdin, OptionalActions::Flush, &quiet).map_err(|errno| TerminalError::Io {
            action: "turn echo off on",
            source: std::io::Error::from(errno),
        })?;
        Ok(Self {
            original: Some(original),
        })
    }
}

#[cfg(unix)]
impl Drop for EchoOff {
    fn drop(&mut self) {
        use rustix::termios::{OptionalActions, tcsetattr};
        if let Some(original) = &self.original {
            // Echo is restored on a best-effort basis; a terminal that
            // cannot be restored is already in an unusable state.
            let _ = tcsetattr(&std::io::stdin(), OptionalActions::Flush, original);
        }
    }
}

#[cfg(windows)]
struct EchoOff {
    original: Option<u32>,
}

#[cfg(windows)]
impl EchoOff {
    fn new() -> Result<Self, TerminalError> {
        use windows_sys::Win32::System::Console::{
            ENABLE_ECHO_INPUT, GetConsoleMode, GetStdHandle, STD_INPUT_HANDLE, SetConsoleMode,
        };
        let handle = unsafe { GetStdHandle(STD_INPUT_HANDLE) };
        let mut mode = 0u32;
        if unsafe { GetConsoleMode(handle, &mut mode) } == 0 {
            return Ok(Self { original: None });
        }
        if unsafe { SetConsoleMode(handle, mode & !ENABLE_ECHO_INPUT) } == 0 {
            return Err(TerminalError::Io {
                action: "turn echo off on",
                source: std::io::Error::last_os_error(),
            });
        }
        Ok(Self {
            original: Some(mode),
        })
    }
}

#[cfg(windows)]
impl Drop for EchoOff {
    fn drop(&mut self) {
        use windows_sys::Win32::System::Console::{GetStdHandle, STD_INPUT_HANDLE, SetConsoleMode};
        if let Some(mode) = self.original {
            let handle = unsafe { GetStdHandle(STD_INPUT_HANDLE) };
            // Echo is restored on a best-effort basis; a console that
            // cannot be restored is already in an unusable state.
            let _ = unsafe { SetConsoleMode(handle, mode) };
        }
    }
}
