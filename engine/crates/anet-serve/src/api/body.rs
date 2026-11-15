//! A request body read in exact amounts, for the imports that stream files to disk
//! (specs/0032 and specs/0047).

use crate::errors::ServeError;
use bytes::Bytes;
use std::path::Path;
use std::time::Duration;
use tokio_stream::StreamExt;

/// The request body read in exact amounts, with a bounded wait for each
/// piece so a client that stops sending cannot hold the import.
pub(super) struct BodyReader {
    /// The error a refused body is answered with.
    pub refuse: fn(String) -> ServeError,
    pub stream: axum::body::BodyDataStream,
    pub pending: Bytes,
    pub wait: Duration,
}

impl BodyReader {
    pub async fn next_piece(&mut self) -> Result<Option<Bytes>, ServeError> {
        if !self.pending.is_empty() {
            return Ok(Some(std::mem::take(&mut self.pending)));
        }
        loop {
            match tokio::time::timeout(self.wait, self.stream.next()).await {
                Err(_) => {
                    return Err((self.refuse)(format!(
                        "no part of the body arrived within {} seconds",
                        self.wait.as_secs()
                    )));
                }
                Ok(None) => return Ok(None),
                Ok(Some(Err(error))) => {
                    return Err((self.refuse)(format!(
                        "the body could not be read: {error}"
                    )));
                }
                Ok(Some(Ok(piece))) if piece.is_empty() => continue,
                Ok(Some(Ok(piece))) => return Ok(Some(piece)),
            }
        }
    }

    pub async fn read_exact(
        &mut self,
        count: u64,
        what: &str,
        mut sink: impl FnMut(&[u8]) -> Result<(), ServeError>,
    ) -> Result<(), ServeError> {
        let mut remaining = count;
        while remaining > 0 {
            let mut piece = self.next_piece().await?.ok_or_else(|| {
                (self.refuse)(format!(
                    "the body ended {remaining} bytes before the end of {what}"
                ))
            })?;
            let take = usize::try_from(remaining)
                .unwrap_or(usize::MAX)
                .min(piece.len());
            sink(&piece[..take])?;
            self.pending = piece.split_off(take);
            remaining -= take as u64;
        }
        Ok(())
    }

    pub async fn expect_end(&mut self) -> Result<(), ServeError> {
        match self.next_piece().await? {
            None => Ok(()),
            Some(_) => Err((self.refuse)(
                "the body is longer than the files the manifest lists".to_string(),
            )),
        }
    }
}

/// A new private file in a staging directory, never through a link.
pub(super) fn create_staged_file(path: &Path) -> Result<std::fs::File, ServeError> {
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600).custom_flags(libc::O_NOFOLLOW);
    }
    options.open(path).map_err(ServeError::io("create", path))
}
