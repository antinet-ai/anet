//! Who is at the other end of a named pipe (specs/0168). Windows shows the
//! account of a client that opened the pipe with its default settings only
//! after the server has read from it, so those first bytes are kept and
//! handed on in front of the rest.

use anet_trust::windows_security::pipe_client_account_sid;
use anet_trust::{PeerAccount, PeerIdentity};
use std::io;
use std::os::windows::io::{AsHandle, AsRawHandle};
use std::pin::Pin;
use std::task::{Context, Poll};
use std::time::Duration;
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, ReadBuf};
use tokio::net::windows::named_pipe::NamedPipeServer;
use windows_sys::Win32::Foundation::ERROR_CANNOT_IMPERSONATE;
use windows_sys::Win32::System::Pipes::GetNamedPipeClientProcessId;

/// How long such a client has to send its first bytes (WSC-5).
pub const FIRST_BYTES_DEADLINE: Duration = Duration::from_secs(10);
const FIRST_BYTES: usize = 4096;

/// A pipe whose first bytes may have been read before its client was known.
pub struct ClientPipe {
    read_ahead: Vec<u8>,
    handed_on: usize,
    pipe: NamedPipeServer,
}

pub async fn identify(
    mut pipe: NamedPipeServer,
    deadline: Duration,
) -> io::Result<(ClientPipe, PeerIdentity)> {
    let mut read_ahead = Vec::new();
    let sid = match pipe_client_account_sid(pipe.as_handle()) {
        Err(error) if error.raw_os_error() == Some(ERROR_CANNOT_IMPERSONATE as i32) => {
            read_ahead = first_bytes(&mut pipe, deadline).await?;
            pipe_client_account_sid(pipe.as_handle())?
        }
        sid => sid?,
    };
    let mut pid = 0u32;
    if unsafe { GetNamedPipeClientProcessId(pipe.as_raw_handle(), &mut pid) } == 0 {
        return Err(io::Error::last_os_error());
    }
    let peer = PeerIdentity {
        account: PeerAccount::Windows { sid },
        pid: Some(pid),
        network_address: None,
    };
    Ok((
        ClientPipe {
            read_ahead,
            handed_on: 0,
            pipe,
        },
        peer,
    ))
}

async fn first_bytes(pipe: &mut NamedPipeServer, deadline: Duration) -> io::Result<Vec<u8>> {
    let mut bytes = vec![0u8; FIRST_BYTES];
    let read = tokio::time::timeout(deadline, pipe.read(&mut bytes))
        .await
        .map_err(|_| {
            io::Error::new(
                io::ErrorKind::TimedOut,
                "the client sent nothing it could be identified by in time",
            )
        })??;
    if read == 0 {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "the client closed the pipe before it could be identified",
        ));
    }
    bytes.truncate(read);
    Ok(bytes)
}

impl AsyncRead for ClientPipe {
    fn poll_read(
        mut self: Pin<&mut Self>,
        context: &mut Context<'_>,
        buffer: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        let waiting = &self.read_ahead[self.handed_on..];
        if waiting.is_empty() {
            return Pin::new(&mut self.pipe).poll_read(context, buffer);
        }
        let count = waiting.len().min(buffer.remaining());
        buffer.put_slice(&waiting[..count]);
        self.handed_on += count;
        Poll::Ready(Ok(()))
    }
}

impl AsyncWrite for ClientPipe {
    fn poll_write(
        mut self: Pin<&mut Self>,
        context: &mut Context<'_>,
        bytes: &[u8],
    ) -> Poll<io::Result<usize>> {
        Pin::new(&mut self.pipe).poll_write(context, bytes)
    }

    fn poll_flush(mut self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.pipe).poll_flush(context)
    }

    fn poll_shutdown(mut self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.pipe).poll_shutdown(context)
    }

    fn poll_write_vectored(
        mut self: Pin<&mut Self>,
        context: &mut Context<'_>,
        buffers: &[io::IoSlice<'_>],
    ) -> Poll<io::Result<usize>> {
        Pin::new(&mut self.pipe).poll_write_vectored(context, buffers)
    }

    fn is_write_vectored(&self) -> bool {
        self.pipe.is_write_vectored()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::OpenOptions;
    use std::io::Write;
    use std::os::windows::fs::OpenOptionsExt;
    use tokio::net::windows::named_pipe::ServerOptions;
    use windows_sys::Win32::Storage::FileSystem::SECURITY_ANONYMOUS;

    const LONG: Duration = Duration::from_secs(20);
    const SHORT: Duration = Duration::from_millis(100);

    fn pipe(test: &str) -> (String, NamedPipeServer) {
        let name = format!(r"\\.\pipe\anet-client-test-{}-{test}", std::process::id());
        let server = ServerOptions::new()
            .first_pipe_instance(true)
            .create(&name)
            .unwrap();
        (name, server)
    }

    #[tokio::test]
    async fn a_client_with_default_settings_that_writes_late_is_identified() {
        let (name, server) = pipe("late");
        let mut client = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&name)
            .unwrap();
        server.connect().await.unwrap();
        let writer = std::thread::spawn(move || {
            std::thread::sleep(SHORT);
            client.write_all(b"first and ").unwrap();
            std::thread::sleep(SHORT);
            client.write_all(b"second").unwrap();
            client
        });
        let (mut stream, peer) = identify(server, LONG).await.unwrap();
        let mut received = [0u8; 16];
        stream.read_exact(&mut received).await.unwrap();
        assert_eq!(&received, b"first and second");
        assert_eq!(peer.pid, Some(std::process::id()));
        let own = anet_trust::windows_security::current_account_sid().unwrap();
        assert!(matches!(peer.account, PeerAccount::Windows { sid } if sid == own));
        drop(writer.join().unwrap());
    }

    #[tokio::test]
    async fn an_anonymous_client_is_refused() {
        let (name, server) = pipe("anonymous");
        let mut client = OpenOptions::new()
            .read(true)
            .write(true)
            .security_qos_flags(SECURITY_ANONYMOUS)
            .open(&name)
            .unwrap();
        server.connect().await.unwrap();
        client.write_all(b"hello").unwrap();
        assert!(identify(server, LONG).await.is_err());
    }

    #[tokio::test]
    async fn a_silent_client_is_refused_at_the_deadline() {
        let (name, server) = pipe("silent");
        let _client = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&name)
            .unwrap();
        server.connect().await.unwrap();
        let Err(refused) = identify(server, SHORT).await else {
            panic!("a client that sent nothing was identified");
        };
        assert_eq!(refused.kind(), io::ErrorKind::TimedOut);
    }
}
