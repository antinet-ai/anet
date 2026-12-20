//! A request body read in exact amounts, for the imports that stream files to disk
//! (specs/0032, specs/0047 and specs/0067).

use crate::errors::ServeError;
use anet_trust::FileEntry;
use anet_trust::digest::Sha256Stream;
use axum::body::Body;
use axum::http::HeaderMap;
use bytes::Bytes;
use serde::de::DeserializeOwned;
use std::io::Write;
use std::path::Path;
use std::time::Duration;
use tokio_stream::StreamExt;

/// The most an import's JSON description may hold.
const MAX_IMPORT_DESCRIPTION_BYTES: u64 = 64 << 10;
/// How long an import waits for the next part of its body.
pub(super) const IMPORT_PIECE_WAIT: Duration = Duration::from_secs(60);

/// The start of an import body: a JSON description, whose length the header
/// `length_header` gives, of the files whose bytes follow it (specs/0047
/// TSV-3, specs/0067 TMF-3). The reader is left at the first file's bytes.
pub(super) async fn read_import_description<Description: DeserializeOwned>(
    headers: &HeaderMap,
    length_header: &str,
    body: Body,
    refuse: fn(String) -> ServeError,
) -> Result<(Description, BodyReader), ServeError> {
    let length = headers
        .get(length_header)
        .and_then(|value| value.to_str().ok())
        .and_then(|text| text.parse::<u64>().ok())
        .ok_or_else(|| {
            refuse(format!(
                "the {length_header} header must give the import description's length"
            ))
        })?;
    if length == 0 || length > MAX_IMPORT_DESCRIPTION_BYTES {
        return Err(refuse(format!(
            "the import description must be 1 to {MAX_IMPORT_DESCRIPTION_BYTES} bytes, not {length}"
        )));
    }
    let mut reader = BodyReader {
        refuse,
        stream: body.into_data_stream(),
        pending: Bytes::new(),
        wait: IMPORT_PIECE_WAIT,
    };
    let mut description_bytes = Vec::new();
    reader
        .read_exact(length, "the import description", |piece| {
            description_bytes.extend_from_slice(piece);
            Ok(())
        })
        .await?;
    let description = serde_json::from_slice(&description_bytes)
        .map_err(|error| refuse(format!("the import description is not valid: {error}")))?;
    Ok((description, reader))
}

/// Writes each file's bytes, in order, to a new private file in `staging`
/// under the name given beside its size, and refuses a body that goes on
/// past the last one.
/// Each file is hashed as its bytes are written, so signing it needs no
/// second read (specs/0147, TWI-5); the entries come back in `files` order.
pub(super) async fn stage_files(
    reader: &mut BodyReader,
    staging: &Path,
    files: &[(String, u64)],
) -> Result<Vec<FileEntry>, ServeError> {
    let mut staged_entries = Vec::with_capacity(files.len());
    for (name, size) in files {
        let path = staging.join(name);
        let mut staged = create_staged_file(&path)?;
        let mut hash = Sha256Stream::new();
        reader
            .read_exact(*size, name, |piece| {
                hash.update(piece);
                staged
                    .write_all(piece)
                    .map_err(ServeError::io("write", &path))
            })
            .await?;
        staged.sync_all().map_err(ServeError::io("sync", &path))?;
        let (sha256, size) = hash.finish();
        staged_entries.push(FileEntry {
            name: name.clone(),
            size,
            sha256,
        });
    }
    reader.expect_end().await?;
    Ok(staged_entries)
}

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
