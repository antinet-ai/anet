//! A file on its way: what arrived is hashed as it is written, and a file
//! that is published in raw pieces is checked piece by piece (specs/0161;
//! specs/0178, WPM-10, WPM-11).

use crate::fetch::{HeaderLook, RangeSource, is_interruption};
use crate::https::IDLE_TIMEOUT;
use crate::{PinnedFile, Progress, PullError};
use anet_gguf::GgufHeader;
use aws_lc_rs::digest::{Context, SHA256, digest};
use http_body_util::BodyExt;
use std::io::SeekFrom;
use std::path::{Path, PathBuf};
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncSeekExt, AsyncWriteExt};

/// How many times in a row a connection may fail without bringing a byte.
pub(crate) const MAX_IDLE_ATTEMPTS: u32 = 5;
const HASH_BUFFER_BYTES: usize = 1 << 20;

/// The one file a download makes: from one published file, or from the raw
/// pieces of it in order.
pub(crate) struct Target<'files> {
    pieces: &'files [PinnedFile],
    /// The file's name in the staging folder, without its ending.
    pub(crate) key: String,
    pub(crate) size: u64,
}

impl<'files> Target<'files> {
    pub(crate) fn whole(pinned: &'files PinnedFile) -> Self {
        Self {
            pieces: std::slice::from_ref(pinned),
            key: pinned.sha256.clone(),
            size: pinned.size,
        }
    }

    pub(crate) fn joined(pieces: &'files [PinnedFile]) -> Result<Self, PullError> {
        Ok(Self {
            pieces,
            key: joined_key(pieces),
            size: crate::download::total_size(pieces)?,
        })
    }
}

/// What a joined file is known by before its own digest is: the SHA-256 of
/// its pieces' digests and sizes in order (WPM-11).
pub fn joined_key(pieces: &[PinnedFile]) -> String {
    let list: String = pieces
        .iter()
        .map(|piece| format!("{} {}\n", piece.sha256, piece.size))
        .collect();
    to_lower_hex(digest(&SHA256, list.as_bytes()).as_ref())
}

/// Held under its target's key by one pull at a time.
pub(crate) struct Unfinished<'files> {
    pub(crate) path: PathBuf,
    file: tokio::fs::File,
    target: &'files Target<'files>,
    hasher: Context,
    pub(crate) received: u64,
    piece: PieceUnderWay,
}

/// The piece that arrives now, and what it takes to begin it again.
struct PieceUnderWay {
    index: usize,
    starts_at: u64,
    whole_before: Context,
    /// Only where there are several: one piece has the whole's digest.
    hasher: Option<Context>,
}

impl PieceUnderWay {
    fn first(target: &Target<'_>) -> Self {
        Self {
            index: 0,
            starts_at: 0,
            whole_before: Context::new(&SHA256),
            hasher: (target.pieces.len() > 1).then(|| Context::new(&SHA256)),
        }
    }
}

impl<'files> Unfinished<'files> {
    /// Opens what an earlier pull left, hashing it, or a new empty file.
    pub(crate) async fn open(
        staging: &Path,
        target: &'files Target<'files>,
    ) -> Result<Self, PullError> {
        let path = staging.join(format!("{}.partial", target.key));
        let failed = |source| PullError::Io {
            path: path.clone(),
            source,
        };
        let mut options = std::fs::OpenOptions::new();
        options.read(true).write(true).create(true).truncate(false);
        #[cfg(unix)]
        std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
        let file = options.open(&path).map_err(failed)?;
        file.try_lock().map_err(|error| match error {
            std::fs::TryLockError::WouldBlock => PullError::UnderWay(target.pieces[0].file.clone()),
            std::fs::TryLockError::Error(source) => failed(source),
        })?;
        // A file an older release left was created with the account's umask.
        #[cfg(unix)]
        file.set_permissions(std::os::unix::fs::PermissionsExt::from_mode(0o600))
            .map_err(failed)?;
        let length = file.metadata().map_err(failed)?.len();
        let mut unfinished = Self::of(path.clone(), tokio::fs::File::from_std(file), target);
        if length > target.size || !unfinished.hash_what_is_there().await? {
            unfinished.begin_piece_again().await?;
        }
        Ok(unfinished)
    }

    pub(crate) fn of(path: PathBuf, file: tokio::fs::File, target: &'files Target<'files>) -> Self {
        Self {
            path,
            file,
            target,
            hasher: Context::new(&SHA256),
            received: 0,
            piece: PieceUnderWay::first(target),
        }
    }

    /// The SHA-256 of what is there, in hexadecimal.
    pub(crate) fn digest(&self) -> String {
        to_lower_hex(self.hasher.clone().finish().as_ref())
    }

    /// Whether every byte is there and right.
    pub(crate) fn is_complete(&self) -> bool {
        self.received == self.target.size
            && (self.target.pieces.len() > 1 || self.digest() == self.target.key)
    }

    fn io_error(&self, source: std::io::Error) -> PullError {
        PullError::Io {
            path: self.path.clone(),
            source,
        }
    }

    fn pinned(&self) -> &'files PinnedFile {
        &self.target.pieces[self.piece.index.min(self.target.pieces.len() - 1)]
    }

    fn piece_ends_at(&self) -> u64 {
        self.piece.starts_at + self.pinned().size
    }

    /// Hashes the file from its start, and answers whether each piece that
    /// is there whole is right. It stops at the first that is not.
    pub(crate) async fn hash_what_is_there(&mut self) -> Result<bool, PullError> {
        let mut buffer = vec![0u8; HASH_BUFFER_BYTES];
        loop {
            let left = usize::try_from(self.piece_ends_at() - self.received)
                .map_or(HASH_BUFFER_BYTES, |left| left.min(HASH_BUFFER_BYTES));
            let read = self
                .file
                .read(&mut buffer[..left])
                .await
                .map_err(|source| self.io_error(source))?;
            if read == 0 {
                return Ok(true);
            }
            self.count(&buffer[..read]);
            if self.received == self.piece_ends_at() && self.finish_piece().is_err() {
                return Ok(false);
            }
        }
    }

    fn count(&mut self, data: &[u8]) {
        self.hasher.update(data);
        if let Some(hasher) = &mut self.piece.hasher {
            hasher.update(data);
        }
        self.received += data.len() as u64;
    }

    /// Checks the piece that has all its bytes and begins the next one. The
    /// digest of a file in one piece is checked at the file's end.
    fn finish_piece(&mut self) -> Result<(), PullError> {
        let Some(hasher) = &self.piece.hasher else {
            return Ok(());
        };
        let actual = to_lower_hex(hasher.clone().finish().as_ref());
        let expected = &self.pinned().sha256;
        if actual != *expected {
            return Err(PullError::Digest {
                expected: expected.clone(),
                actual,
            });
        }
        self.piece = PieceUnderWay {
            index: self.piece.index + 1,
            starts_at: self.received,
            whole_before: self.hasher.clone(),
            hasher: Some(Context::new(&SHA256)),
        };
        Ok(())
    }

    /// Takes the piece under way out of the file; the pieces before it stay.
    async fn begin_piece_again(&mut self) -> Result<(), PullError> {
        self.file
            .set_len(self.piece.starts_at)
            .await
            .map_err(|source| self.io_error(source))?;
        self.file
            .seek(SeekFrom::Start(self.piece.starts_at))
            .await
            .map_err(|source| self.io_error(source))?;
        self.hasher = self.piece.whole_before.clone();
        self.received = self.piece.starts_at;
        if let Some(hasher) = &mut self.piece.hasher {
            *hasher = Context::new(&SHA256);
        }
        Ok(())
    }

    /// Receives the rest of the file and checks the whole of it.
    pub(crate) async fn complete<Source: RangeSource>(
        &mut self,
        source: &Source,
        mut look: HeaderLook<'_>,
        progress: &mut dyn Progress,
    ) -> Result<GgufHeader, PullError> {
        progress.advanced(self.received, self.target.size);
        look.when_due(self, self.target.size).await?;
        self.receive_all(source, &mut look, progress).await?;
        self.file
            .sync_all()
            .await
            .map_err(|source| self.io_error(source))?;
        if !self.is_complete() {
            return Err(PullError::Digest {
                expected: self.target.key.clone(),
                actual: self.digest(),
            });
        }
        let header = self.read_header(self.target.size).await?;
        look.ask(&header)?;
        Ok(header)
    }

    /// Receives until the file has its size, opening the connection again
    /// after an interruption (PFR-5). One that never brought a byte in this
    /// pull is answered at once: the machine is offline or the hub is down,
    /// and waiting would only hide it.
    async fn receive_all<Source: RangeSource>(
        &mut self,
        source: &Source,
        look: &mut HeaderLook<'_>,
        progress: &mut dyn Progress,
    ) -> Result<(), PullError> {
        let mut idle_attempts = 0;
        let mut brought_bytes = false;
        while self.received < self.target.size {
            let before = self.received;
            let received = self.receive_piece(source, look, progress).await;
            if self.received != before {
                brought_bytes = true;
                idle_attempts = 0;
            }
            let Err(error) = received else {
                continue;
            };
            idle_attempts += 1;
            if !is_interruption(&error) || !brought_bytes || idle_attempts > MAX_IDLE_ATTEMPTS {
                return Err(error);
            }
            let wait = Duration::from_secs(1 << (idle_attempts - 1));
            progress.interrupted(&error, wait);
            tokio::time::sleep(wait).await;
        }
        Ok(())
    }

    /// Receives the piece under way to its end and checks it. A wrong one of
    /// several is taken out and named, so that the next pull keeps the
    /// pieces before it (WPM-10).
    async fn receive_piece<Source: RangeSource>(
        &mut self,
        source: &Source,
        look: &mut HeaderLook<'_>,
        progress: &mut dyn Progress,
    ) -> Result<(), PullError> {
        let received = match self.receive(source, look, progress).await {
            Ok(()) if self.received == self.piece_ends_at() => self.finish_piece(),
            Ok(()) => Err(PullError::Size {
                expected: self.pinned().size,
                actual: self.received - self.piece.starts_at,
            }),
            Err(error) => Err(error),
        };
        match received {
            Err(cause @ (PullError::Size { .. } | PullError::Digest { .. }))
                if self.target.pieces.len() > 1 =>
            {
                let piece = self.pinned().file.clone();
                self.begin_piece_again().await?;
                Err(PullError::WrongPiece {
                    piece,
                    cause: Box::new(cause),
                })
            }
            received => received,
        }
    }

    /// Receives over one connection until its body ends.
    async fn receive<Source: RangeSource>(
        &mut self,
        source: &Source,
        look: &mut HeaderLook<'_>,
        progress: &mut dyn Progress,
    ) -> Result<(), PullError> {
        let pinned = self.pinned();
        let from = self.received - self.piece.starts_at;
        let answer = source.open(pinned, from).await?;
        if answer.starts_at != from {
            self.begin_piece_again().await?;
        }
        let mut body = answer.body;
        loop {
            let frame = match tokio::time::timeout(IDLE_TIMEOUT, body.frame()).await {
                Ok(Some(Ok(frame))) => frame,
                Ok(None) => break,
                Ok(Some(Err(error))) => {
                    self.flush().await?;
                    return Err(PullError::Connection {
                        host: pinned.download_url(),
                        reason: error.to_string(),
                    });
                }
                Err(_) => {
                    self.flush().await?;
                    return Err(PullError::Stalled {
                        host: pinned.download_url(),
                        seconds: IDLE_TIMEOUT.as_secs(),
                    });
                }
            };
            let Some(data) = frame.data_ref() else {
                continue;
            };
            let received = self.received - self.piece.starts_at + data.len() as u64;
            if received > pinned.size {
                return Err(PullError::Size {
                    expected: pinned.size,
                    actual: received,
                });
            }
            self.file
                .write_all(data)
                .await
                .map_err(|source| self.io_error(source))?;
            self.count(data);
            progress.advanced(self.received, self.target.size);
            look.when_due(self, self.target.size).await?;
        }
        self.flush().await
    }

    pub(crate) fn is_in_the_first_of_several(&self) -> bool {
        self.target.pieces.len() > 1 && self.piece.starts_at == 0
    }

    /// Reads the header from the start of the file and returns to its end.
    /// The lock belongs to the open file, so on Windows a second opening of
    /// it could not read; this reads through the same one.
    pub(crate) async fn read_header(&mut self, file_bytes: u64) -> Result<GgufHeader, PullError> {
        self.flush().await?;
        self.file
            .rewind()
            .await
            .map_err(|source| self.io_error(source))?;
        let start = self
            .file
            .try_clone()
            .await
            .map_err(|source| self.io_error(source))?
            .into_std()
            .await;
        let header = anet_gguf::read_reader(start, file_bytes);
        self.file
            .seek(SeekFrom::Start(self.received))
            .await
            .map_err(|source| self.io_error(source))?;
        Ok(header?)
    }

    async fn flush(&mut self) -> Result<(), PullError> {
        self.file
            .flush()
            .await
            .map_err(|source| self.io_error(source))
    }
}

fn to_lower_hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}
