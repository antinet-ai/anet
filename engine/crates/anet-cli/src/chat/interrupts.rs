//! Ctrl-C while a chat runs (TCH-10): caught, so it stops a reply or the
//! wait for one instead of ending the process.

use std::io;
use std::time::Duration;

/// A listener held for the whole chat. An interrupt that arrives while
/// nobody waits is kept until the next wait, so none is lost.
pub struct Interrupts {
    #[cfg(unix)]
    signal: tokio::signal::unix::Signal,
    #[cfg(windows)]
    signal: tokio::signal::windows::CtrlC,
}

impl Interrupts {
    pub fn listen() -> io::Result<Self> {
        #[cfg(unix)]
        let signal = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::interrupt())?;
        #[cfg(windows)]
        let signal = tokio::signal::windows::ctrl_c()?;
        Ok(Self { signal })
    }

    /// The next Ctrl-C. Safe to cancel.
    pub async fn next(&mut self) -> io::Result<()> {
        match self.signal.recv().await {
            Some(()) => Ok(()),
            None => Err(io::Error::other("the Ctrl-C listener has stopped")),
        }
    }

    /// Forgets a Ctrl-C pressed again while the last one was being handled,
    /// so a double press that stops a reply does not also reach the prompt.
    pub async fn forget_pending(&mut self) -> io::Result<()> {
        match tokio::time::timeout(Duration::ZERO, self.next()).await {
            Ok(result) => result,
            Err(_nothing_pending) => Ok(()),
        }
    }
}
