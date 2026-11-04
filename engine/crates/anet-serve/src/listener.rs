//! The local listener (specs/0015, SRV-1, SRV-2): a Unix domain socket or a
//! Windows named pipe whose every accepted connection carries the peer's
//! operating-system identity, read before any byte, and whose streams end
//! their connection's sessions when they close (SRV-7).

use crate::peer::ConnectionInfo;
use crate::sessions::ConnectionSessions;
use anet_trust::{SecurityEvent, SecurityEventKind, SecurityLog};
use axum::extract::connect_info::Connected;
use axum::serve::{IncomingStream, Listener};
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::task::{Context, Poll};
use std::time::Duration;
use tokio::io::{AsyncRead, AsyncWrite, ReadBuf};

const SOURCE: &str = env!("CARGO_PKG_NAME");

/// A connection's stream that reports its close.
pub struct TrackedStream<S> {
    inner: S,
    connection_id: u64,
    sessions: Arc<ConnectionSessions>,
}

impl<S> Drop for TrackedStream<S> {
    fn drop(&mut self) {
        self.sessions.connection_closed(self.connection_id);
    }
}

impl<S: AsyncRead + Unpin> AsyncRead for TrackedStream<S> {
    fn poll_read(
        mut self: Pin<&mut Self>,
        context: &mut Context<'_>,
        buffer: &mut ReadBuf<'_>,
    ) -> Poll<std::io::Result<()>> {
        Pin::new(&mut self.inner).poll_read(context, buffer)
    }
}

impl<S: AsyncWrite + Unpin> AsyncWrite for TrackedStream<S> {
    fn poll_write(
        mut self: Pin<&mut Self>,
        context: &mut Context<'_>,
        bytes: &[u8],
    ) -> Poll<std::io::Result<usize>> {
        Pin::new(&mut self.inner).poll_write(context, bytes)
    }

    fn poll_flush(
        mut self: Pin<&mut Self>,
        context: &mut Context<'_>,
    ) -> Poll<std::io::Result<()>> {
        Pin::new(&mut self.inner).poll_flush(context)
    }

    fn poll_shutdown(
        mut self: Pin<&mut Self>,
        context: &mut Context<'_>,
    ) -> Poll<std::io::Result<()>> {
        Pin::new(&mut self.inner).poll_shutdown(context)
    }

    fn poll_write_vectored(
        mut self: Pin<&mut Self>,
        context: &mut Context<'_>,
        buffers: &[std::io::IoSlice<'_>],
    ) -> Poll<std::io::Result<usize>> {
        Pin::new(&mut self.inner).poll_write_vectored(context, buffers)
    }

    fn is_write_vectored(&self) -> bool {
        self.inner.is_write_vectored()
    }
}

/// Shared by both listeners: numbers connections and records refusals.
struct Accepting {
    log: Arc<SecurityLog>,
    sessions: Arc<ConnectionSessions>,
    next_connection_id: AtomicU64,
}

impl Accepting {
    fn refuse(&self, error: &dyn std::fmt::Display) {
        let event = SecurityEvent::new(SecurityEventKind::PeerRefused, SOURCE)
            .display_field("error", error);
        if let Err(log_error) = self.log.record(event) {
            tracing::error!(%log_error, "could not record a refused peer");
        }
    }

    fn track<S>(
        &self,
        stream: S,
        peer: anet_trust::PeerIdentity,
    ) -> (TrackedStream<S>, ConnectionInfo) {
        let id = self.next_connection_id.fetch_add(1, Ordering::SeqCst);
        (
            TrackedStream {
                inner: stream,
                connection_id: id,
                sessions: Arc::clone(&self.sessions),
            },
            ConnectionInfo { id, peer },
        )
    }
}

async fn accept_backoff(error: std::io::Error) {
    tracing::error!(%error, "accept failed; retrying");
    tokio::time::sleep(Duration::from_millis(50)).await;
}

#[cfg(unix)]
pub struct PeerListener {
    inner: tokio::net::UnixListener,
    accepting: Accepting,
}

#[cfg(unix)]
impl PeerListener {
    pub fn new(
        inner: tokio::net::UnixListener,
        log: Arc<SecurityLog>,
        sessions: Arc<ConnectionSessions>,
    ) -> Self {
        Self {
            inner,
            accepting: Accepting {
                log,
                sessions,
                next_connection_id: AtomicU64::new(1),
            },
        }
    }
}

#[cfg(unix)]
impl Listener for PeerListener {
    type Io = TrackedStream<tokio::net::UnixStream>;
    type Addr = ConnectionInfo;

    async fn accept(&mut self) -> (Self::Io, Self::Addr) {
        loop {
            match self.inner.accept().await {
                Ok((stream, _)) => match crate::peer::unix_peer(&stream) {
                    Ok(peer) => return self.accepting.track(stream, peer),
                    Err(error) => {
                        self.accepting.refuse(&error);
                        drop(stream);
                    }
                },
                Err(error) => accept_backoff(error).await,
            }
        }
    }

    fn local_addr(&self) -> std::io::Result<Self::Addr> {
        Err(std::io::Error::other(
            "a peer listener has no address of its own",
        ))
    }
}

#[cfg(unix)]
impl Connected<IncomingStream<'_, PeerListener>> for ConnectionInfo {
    fn connect_info(stream: IncomingStream<'_, PeerListener>) -> Self {
        stream.remote_addr().clone()
    }
}

#[cfg(windows)]
pub struct PeerListener {
    pipe_name: std::ffi::OsString,
    security: anet_trust::windows_security::PipeSecurity,
    pending: Option<tokio::net::windows::named_pipe::NamedPipeServer>,
    accepting: Accepting,
}

#[cfg(windows)]
impl PeerListener {
    /// Creates the first pipe instance; later instances are created as
    /// connections are accepted.
    pub fn new(
        pipe_name: std::ffi::OsString,
        security: anet_trust::windows_security::PipeSecurity,
        log: Arc<SecurityLog>,
        sessions: Arc<ConnectionSessions>,
    ) -> std::io::Result<Self> {
        let mut listener = Self {
            pipe_name,
            security,
            pending: None,
            accepting: Accepting {
                log,
                sessions,
                next_connection_id: AtomicU64::new(1),
            },
        };
        listener.pending = Some(listener.create_instance(true)?);
        Ok(listener)
    }

    fn create_instance(
        &self,
        first: bool,
    ) -> std::io::Result<tokio::net::windows::named_pipe::NamedPipeServer> {
        let mut attributes = self.security.attributes();
        let mut options = tokio::net::windows::named_pipe::ServerOptions::new();
        options
            .first_pipe_instance(first)
            .reject_remote_clients(true);
        // The attributes point into `self.security`, which outlives the call.
        unsafe {
            options
                .create_with_security_attributes_raw(&self.pipe_name, (&raw mut attributes).cast())
        }
    }

    fn peer_of(
        server: &tokio::net::windows::named_pipe::NamedPipeServer,
    ) -> std::io::Result<anet_trust::PeerIdentity> {
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::System::Pipes::GetNamedPipeClientProcessId;
        let mut pid = 0u32;
        if unsafe { GetNamedPipeClientProcessId(server.as_raw_handle(), &mut pid) } == 0 {
            return Err(std::io::Error::last_os_error());
        }
        let sid = anet_trust::windows_security::process_account_sid(pid)?;
        Ok(anet_trust::PeerIdentity {
            account: anet_trust::PeerAccount::Windows { sid },
            pid: Some(pid),
        })
    }
}

#[cfg(windows)]
impl Listener for PeerListener {
    type Io = TrackedStream<tokio::net::windows::named_pipe::NamedPipeServer>;
    type Addr = ConnectionInfo;

    async fn accept(&mut self) -> (Self::Io, Self::Addr) {
        loop {
            let server = match self.pending.take() {
                Some(server) => server,
                None => match self.create_instance(false) {
                    Ok(server) => server,
                    Err(error) => {
                        accept_backoff(error).await;
                        continue;
                    }
                },
            };
            if let Err(error) = server.connect().await {
                accept_backoff(error).await;
                continue;
            }
            // The next instance is created before this one is handed out,
            // so a client arriving now finds a pipe to open.
            match self.create_instance(false) {
                Ok(next) => self.pending = Some(next),
                Err(error) => tracing::error!(%error, "could not create the next pipe instance"),
            }
            match Self::peer_of(&server) {
                Ok(peer) => return self.accepting.track(server, peer),
                Err(error) => {
                    self.accepting.refuse(&error);
                    drop(server);
                }
            }
        }
    }

    fn local_addr(&self) -> std::io::Result<Self::Addr> {
        Err(std::io::Error::other(
            "a peer listener has no address of its own",
        ))
    }
}

#[cfg(windows)]
impl Connected<IncomingStream<'_, PeerListener>> for ConnectionInfo {
    fn connect_info(stream: IncomingStream<'_, PeerListener>) -> Self {
        stream.remote_addr().clone()
    }
}
