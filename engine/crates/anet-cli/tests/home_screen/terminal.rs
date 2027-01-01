//! `anet` run on a pseudo-terminal of a given size, with what it wrote.

use std::io::{Read, Write};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::os::unix::process::CommandExt;
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

pub const LONGEST_WAIT: Duration = Duration::from_secs(20);

/// `anet` on a pseudo-terminal of a given size, with what it wrote so far.
pub struct OnATerminal {
    child: Child,
    pub terminal: OwnedFd,
    written: Arc<Mutex<Vec<u8>>>,
}

pub fn set_size(terminal: &OwnedFd, columns: u16, rows: u16) {
    let size = libc::winsize {
        ws_row: rows,
        ws_col: columns,
        ws_xpixel: 0,
        ws_ypixel: 0,
    };
    let set = unsafe { libc::ioctl(terminal.as_raw_fd(), libc::TIOCSWINSZ, &size) };
    assert_eq!(set, 0, "{}", std::io::Error::last_os_error());
}

impl OnATerminal {
    pub fn start(
        arguments: &[&str],
        environment: &[(&str, &Path)],
        columns: u16,
        rows: u16,
    ) -> Self {
        let (mut terminal, mut child_end) = (0, 0);
        let opened = unsafe {
            libc::openpty(
                &mut terminal,
                &mut child_end,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            )
        };
        assert_eq!(opened, 0, "{}", std::io::Error::last_os_error());
        let (terminal, child_end) = unsafe {
            (
                OwnedFd::from_raw_fd(terminal),
                OwnedFd::from_raw_fd(child_end),
            )
        };
        set_size(&terminal, columns, rows);
        let mut command = Command::new(env!("CARGO_BIN_EXE_anet"));
        command
            .args(arguments)
            .env_remove("NO_COLOR")
            .env_remove("ANET_SOCKET")
            .env_remove("ANET_HOME")
            .env("TERM", "xterm-256color")
            .stdin(Stdio::from(child_end.try_clone().unwrap()))
            .stdout(Stdio::from(child_end.try_clone().unwrap()))
            .stderr(Stdio::from(child_end));
        for (name, value) in environment {
            command.env(name, value);
        }
        // The pseudo-terminal becomes the child's own terminal, so that it
        // is told of a new size and of a hang-up as in a terminal window.
        unsafe {
            command.pre_exec(|| {
                if libc::setsid() == -1 || libc::ioctl(0, libc::TIOCSCTTY as _, 0) == -1 {
                    return Err(std::io::Error::last_os_error());
                }
                Ok(())
            });
        }
        let child = command.spawn().unwrap();
        let written = Arc::new(Mutex::new(Vec::new()));
        let (collected, mut reading) = (
            Arc::clone(&written),
            std::fs::File::from(terminal.try_clone().unwrap()),
        );
        std::thread::spawn(move || {
            let mut buffer = [0; 4096];
            while let Ok(read) = reading.read(&mut buffer) {
                if read == 0 {
                    return;
                }
                collected.lock().unwrap().extend_from_slice(&buffer[..read]);
            }
        });
        Self {
            child,
            terminal,
            written,
        }
    }

    pub fn text(&self) -> String {
        String::from_utf8_lossy(&self.written.lock().unwrap()).into_owned()
    }

    /// What was written with the escapes taken out, so that words can be
    /// looked for.
    pub fn words(&self) -> String {
        let text = self.text();
        let mut words = String::new();
        let mut characters = text.chars();
        while let Some(character) = characters.next() {
            if character == '\x1b' {
                for escaped in characters.by_ref() {
                    if escaped.is_ascii_alphabetic() {
                        break;
                    }
                }
            } else {
                words.push(character);
            }
        }
        words
    }

    /// Waits until `what` was written. The screen writes no cell that
    /// stays blank, so the spaces between words are not compared.
    pub fn wait_for(&self, what: &str) {
        self.wait_for_within(what, LONGEST_WAIT);
    }

    pub fn wait_for_within(&self, what: &str, longest: Duration) {
        let without_spaces = |text: &str| text.replace(' ', "");
        let until = Instant::now() + longest;
        while Instant::now() < until {
            if self.text().contains(what)
                || without_spaces(&self.words()).contains(&without_spaces(what))
            {
                return;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        let words = self.words();
        let tail: String = words
            .chars()
            .rev()
            .take(2400)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect();
        panic!("{what:?} was never written; the last that was:\n{tail}");
    }

    pub fn press(&self, keys: &str) {
        let mut terminal = std::fs::File::from(self.terminal.try_clone().unwrap());
        terminal.write_all(keys.as_bytes()).unwrap();
    }

    pub fn signal(&self, signal: i32) {
        let sent = unsafe { libc::kill(self.child.id() as i32, signal) };
        assert_eq!(sent, 0);
    }

    pub fn mode(&self) -> libc::termios {
        let mut mode = unsafe { std::mem::zeroed() };
        let read = unsafe { libc::tcgetattr(self.terminal.as_raw_fd(), &mut mode) };
        assert_eq!(read, 0);
        mode
    }

    pub fn ends(&mut self) -> Option<i32> {
        let until = Instant::now() + LONGEST_WAIT;
        while Instant::now() < until {
            if let Some(status) = self.child.try_wait().unwrap() {
                return status.code();
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        self.child.kill().unwrap();
        panic!("anet did not end:\n{}", self.words());
    }
}

/// A test that fails leaves no `anet` behind it.
impl Drop for OnATerminal {
    fn drop(&mut self) {
        if matches!(self.child.try_wait(), Ok(None)) {
            // It may have ended between the two calls, which is as good.
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
}

pub fn same_mode(before: &libc::termios, after: &libc::termios) -> bool {
    before.c_iflag == after.c_iflag
        && before.c_oflag == after.c_oflag
        && before.c_cflag == after.c_cflag
        && before.c_lflag == after.c_lflag
}
