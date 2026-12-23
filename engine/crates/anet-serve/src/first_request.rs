//! The bound on a TCP connection's first request (specs/0144, LCF-9; specs/0172, FIM-36).
//! The HTTP server reads request heads with no timer of its own, so a peer
//! that finished its TLS handshake and then sent nothing, or sent its head a
//! byte at a time, would hold one of the listener's bounded places for as
//! long as it liked. The service speaks HTTP/1.1 alone, so the first request
//! has arrived once its head's closing blank line has.

use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll};
use std::time::Duration;
use tokio::io::{AsyncRead, AsyncWrite, ReadBuf};

/// How long a peer has, from its connection or its TLS handshake, to send
/// the whole head of its first request.
pub const FIRST_REQUEST_DEADLINE: Duration = Duration::from_secs(10);

const REQUEST_HEAD_END: &[u8; 4] = b"\r\n\r\n";

/// A stream that fails its reads once the deadline passes before the first
/// request's head has arrived, which ends the connection.
pub struct FirstRequestDeadline<S> {
    inner: S,
    /// `None` once the first request's head has arrived.
    deadline: Option<Pin<Box<tokio::time::Sleep>>>,
    head_end_bytes_matched: usize,
}

impl<S> FirstRequestDeadline<S> {
    pub fn new(inner: S, within: Duration) -> Self {
        Self {
            inner,
            deadline: Some(Box::pin(tokio::time::sleep(within))),
            head_end_bytes_matched: 0,
        }
    }

    fn note_received(&mut self, bytes: &[u8]) {
        for byte in bytes {
            if *byte == REQUEST_HEAD_END[self.head_end_bytes_matched] {
                self.head_end_bytes_matched += 1;
                if self.head_end_bytes_matched == REQUEST_HEAD_END.len() {
                    self.deadline = None;
                    return;
                }
            } else if *byte == b'\r' {
                self.head_end_bytes_matched = 1;
            } else {
                self.head_end_bytes_matched = 0;
            }
        }
    }
}

fn no_first_request() -> std::io::Error {
    std::io::Error::new(
        std::io::ErrorKind::TimedOut,
        format!(
            "no request arrived within {} seconds of the connection",
            FIRST_REQUEST_DEADLINE.as_secs()
        ),
    )
}

impl<S: AsyncRead + Unpin> AsyncRead for FirstRequestDeadline<S> {
    fn poll_read(
        self: Pin<&mut Self>,
        context: &mut Context<'_>,
        buffer: &mut ReadBuf<'_>,
    ) -> Poll<std::io::Result<()>> {
        let this = self.get_mut();
        let filled_before = buffer.filled().len();
        let read = Pin::new(&mut this.inner).poll_read(context, buffer);
        if this.deadline.is_none() {
            return read;
        }
        if let Poll::Ready(Ok(())) = read {
            this.note_received(&buffer.filled()[filled_before..]);
        }
        // Polled after data too, so a head sent a byte at a time is held to
        // the same deadline as one never sent.
        if let Some(deadline) = this.deadline.as_mut()
            && deadline.as_mut().poll(context).is_ready()
        {
            return Poll::Ready(Err(no_first_request()));
        }
        read
    }
}

impl<S: AsyncWrite + Unpin> AsyncWrite for FirstRequestDeadline<S> {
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

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    /// Short, so the tests run in real time; the stream treats any bound alike.
    const TEST_DEADLINE: Duration = Duration::from_millis(300);

    #[tokio::test]
    async fn a_connection_that_sends_nothing_is_closed_at_the_deadline() {
        let (_peer, server) = tokio::io::duplex(1024);
        let mut stream = FirstRequestDeadline::new(server, TEST_DEADLINE);
        let started = tokio::time::Instant::now();
        let mut buffer = [0u8; 64];

        let error = stream.read(&mut buffer).await.unwrap_err();

        assert_eq!(error.kind(), std::io::ErrorKind::TimedOut);
        assert!(started.elapsed() >= TEST_DEADLINE);
    }

    #[tokio::test]
    async fn a_head_sent_a_byte_at_a_time_is_held_to_the_deadline() {
        let (mut peer, server) = tokio::io::duplex(1024);
        let mut stream = FirstRequestDeadline::new(server, TEST_DEADLINE);
        let started = tokio::time::Instant::now();
        let sender = tokio::spawn(async move {
            for byte in b"GET / HTTP/1.1\r\nHost: site\r\n" {
                peer.write_all(&[*byte]).await.unwrap();
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
            peer
        });
        let mut buffer = [0u8; 64];

        let error = loop {
            match stream.read(&mut buffer).await {
                Ok(_) => continue,
                Err(error) => break error,
            }
        };

        assert_eq!(error.kind(), std::io::ErrorKind::TimedOut);
        assert!(started.elapsed() >= TEST_DEADLINE);
        assert!(started.elapsed() < TEST_DEADLINE * 4);
        sender.abort();
    }

    #[tokio::test]
    async fn a_connection_whose_first_head_arrived_has_no_deadline() {
        let (mut peer, server) = tokio::io::duplex(1024);
        let mut stream = FirstRequestDeadline::new(server, TEST_DEADLINE);
        peer.write_all(b"GET / HTTP/1.1\r\nHost: site\r")
            .await
            .unwrap();
        peer.write_all(b"\n\r\n").await.unwrap();
        let mut head = vec![0u8; 30];
        stream.read_exact(&mut head).await.unwrap();

        tokio::time::sleep(TEST_DEADLINE * 3).await;
        peer.write_all(b"next").await.unwrap();
        let mut next = [0u8; 4];
        stream.read_exact(&mut next).await.unwrap();

        assert_eq!(&next, b"next");
    }
}
