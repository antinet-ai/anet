//! One pinned file, from its first byte or from where an earlier pull
//! stopped, checked as a whole before it is handed on (specs/0161).

use crate::https::{HttpsClient, IDLE_TIMEOUT, RangeAnswer};
use crate::{PinnedFile, Progress, PullError};
use anet_gguf::{GgufError, GgufHeader};
use aws_lc_rs::digest::{Context, SHA256};
use bytes::Bytes;
use http_body_util::BodyExt;
use hyper::body::Body;
use std::fmt::Display;
use std::io::{ErrorKind, SeekFrom};
use std::path::{Path, PathBuf};
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncSeekExt, AsyncWriteExt};

/// How many times in a row a connection may fail without bringing a byte.
const MAX_IDLE_ATTEMPTS: u32 = 5;
/// The header is first looked for once this much of a file is there, and
/// again each time that amount has doubled.
const FIRST_HEADER_LOOK_BYTES: u64 = 1 << 20;
const HASH_BUFFER_BYTES: usize = 1 << 20;

/// Decides from a model's header, and the bytes of the files that follow
/// the one it stands in, whether the rest is worth downloading (PFR-2). The
/// refusal says why.
pub type Admission<'a> = dyn Fn(&GgufHeader, u64) -> Result<(), String> + Sync + 'a;

/// Where a file's bytes come from.
pub(crate) trait RangeSource {
    type Body: Body<Data = Bytes, Error: Display> + Unpin;

    /// The file from byte `from`, or from its start where the source does
    /// not give that range.
    async fn open(
        &self,
        pinned: &PinnedFile,
        from: u64,
    ) -> Result<RangeAnswer<Self::Body>, PullError>;
}

impl RangeSource for HttpsClient {
    type Body = hyper::body::Incoming;

    async fn open(
        &self,
        pinned: &PinnedFile,
        from: u64,
    ) -> Result<RangeAnswer<Self::Body>, PullError> {
        self.get_range(
            &pinned.download_url(),
            &pinned.repository,
            from,
            pinned.size,
        )
        .await
    }
}

/// Fetches `pinned` into `staging` and answers with the checked file's path
/// and its header. The bytes are hashed as they arrive, so the file is read
/// again only where an earlier pull left a part of it. `admission` is asked
/// as soon as the header is complete, with the bytes of the files to come.
pub(crate) async fn fetch_file<Source: RangeSource>(
    source: &Source,
    pinned: &PinnedFile,
    staging: &Path,
    admission: Option<(&Admission<'_>, u64)>,
    progress: &mut dyn Progress,
) -> Result<(PathBuf, GgufHeader), PullError> {
    let checked = staging.join(format!("{}.gguf", pinned.sha256));
    if let Some(header) = finished_earlier(&checked, pinned).await? {
        progress.advanced(pinned.size, pinned.size);
        if let Some((admits, further_bytes)) = admission
            && let Err(reason) = admits(&header, further_bytes)
        {
            return Err(remove_file(PullError::DoesNotFit(reason), checked).await);
        }
        return Ok((checked, header));
    }
    let mut unfinished = Unfinished::open(staging, pinned).await?;
    match unfinished
        .complete(source, pinned, admission, progress)
        .await
    {
        Ok(header) => {
            let partial = unfinished.path.clone();
            drop(unfinished);
            tokio::fs::rename(&partial, &checked)
                .await
                .map_err(|source| PullError::Io {
                    path: checked.clone(),
                    source,
                })?;
            Ok((checked, header))
        }
        Err(error) if is_about_the_file(&error) => {
            let path = unfinished.path.clone();
            drop(unfinished);
            Err(remove_file(error, path).await)
        }
        // What arrived is good as far as it goes, so the next pull goes on
        // from it.
        Err(error) => Err(error),
    }
}

/// The header of a file an earlier pull finished and did not hand on, once
/// it is hashed again; `None` where there is none or it changed since, in
/// which case it is removed.
async fn finished_earlier(
    checked: &Path,
    pinned: &PinnedFile,
) -> Result<Option<GgufHeader>, PullError> {
    let failed = |source| PullError::Io {
        path: checked.to_path_buf(),
        source,
    };
    let file = match tokio::fs::File::open(checked).await {
        Ok(file) => file,
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(failed(error)),
    };
    let mut finished = Unfinished::of(checked.to_path_buf(), file);
    finished.hash_what_is_there().await?;
    if finished.received == pinned.size && finished.digest() == pinned.sha256 {
        return finished.read_header(pinned.size).await.map(Some);
    }
    drop(finished);
    tokio::fs::remove_file(checked).await.map_err(failed)?;
    Ok(None)
}

/// Removes what earlier pulls left of `pinned` in `staging`, but for a part
/// that another pull is fetching now. A finished file carries no lock, so
/// it is removed even where another pull is about to hand it on.
pub fn discard(pinned: &PinnedFile, staging: &Path) -> Result<(), PullError> {
    for ending in ["partial", "gguf"] {
        let path = staging.join(format!("{}.{ending}", pinned.sha256));
        let failed = |source| PullError::Io {
            path: path.clone(),
            source,
        };
        let file = match std::fs::OpenOptions::new().write(true).open(&path) {
            Ok(file) => file,
            Err(error) if error.kind() == ErrorKind::NotFound => continue,
            Err(error) => return Err(failed(error)),
        };
        match file.try_lock() {
            Ok(()) => {}
            Err(std::fs::TryLockError::WouldBlock) => continue,
            Err(std::fs::TryLockError::Error(error)) => return Err(failed(error)),
        }
        // Windows removes no file that is open.
        drop(file);
        std::fs::remove_file(&path).map_err(failed)?;
    }
    Ok(())
}

/// Removes `path` because of `cause` and answers with it, naming a file
/// that could not be removed beside it.
pub(crate) async fn remove_file(cause: PullError, path: PathBuf) -> PullError {
    match tokio::fs::remove_file(&path).await {
        Ok(()) => cause,
        Err(source) => PullError::Cleanup {
            cause: Box::new(cause),
            path,
            source,
        },
    }
}

/// Whether the file itself is wrong or unwanted, so that keeping it for the
/// next pull would be of no use (PFR-6).
pub(crate) fn is_about_the_file(error: &PullError) -> bool {
    matches!(
        error,
        PullError::Size { .. }
            | PullError::Digest { .. }
            | PullError::Header(_)
            | PullError::DoesNotFit(_)
    )
}

/// Whether the connection is at fault rather than the file.
pub(crate) fn is_interruption(error: &PullError) -> bool {
    match error {
        PullError::Connection { .. } | PullError::Stalled { .. } => true,
        PullError::Status { status, .. } => *status == 429 || *status >= 500,
        _ => false,
    }
}

/// A file on its way, held under its digest's name by one pull at a time.
struct Unfinished {
    path: PathBuf,
    file: tokio::fs::File,
    hasher: Context,
    received: u64,
}

impl Unfinished {
    /// Opens what an earlier pull left, hashing it, or a new empty file.
    async fn open(staging: &Path, pinned: &PinnedFile) -> Result<Self, PullError> {
        let path = staging.join(format!("{}.partial", pinned.sha256));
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
            std::fs::TryLockError::WouldBlock => PullError::UnderWay(pinned.file.clone()),
            std::fs::TryLockError::Error(source) => failed(source),
        })?;
        // A file an older release left was created with the account's umask.
        #[cfg(unix)]
        file.set_permissions(std::os::unix::fs::PermissionsExt::from_mode(0o600))
            .map_err(failed)?;
        let length = file.metadata().map_err(failed)?.len();
        let mut unfinished = Self::of(path.clone(), tokio::fs::File::from_std(file));
        if length > pinned.size {
            unfinished.start_over().await?;
        } else {
            unfinished.hash_what_is_there().await?;
        }
        Ok(unfinished)
    }

    fn of(path: PathBuf, file: tokio::fs::File) -> Self {
        Self {
            path,
            file,
            hasher: Context::new(&SHA256),
            received: 0,
        }
    }

    /// The SHA-256 of what is there, in hexadecimal.
    fn digest(&self) -> String {
        to_lower_hex(self.hasher.clone().finish().as_ref())
    }

    fn io_error(&self, source: std::io::Error) -> PullError {
        PullError::Io {
            path: self.path.clone(),
            source,
        }
    }

    async fn hash_what_is_there(&mut self) -> Result<(), PullError> {
        let mut buffer = vec![0u8; HASH_BUFFER_BYTES];
        loop {
            let read = self
                .file
                .read(&mut buffer)
                .await
                .map_err(|source| self.io_error(source))?;
            if read == 0 {
                return Ok(());
            }
            self.hasher.update(&buffer[..read]);
            self.received += read as u64;
        }
    }

    async fn start_over(&mut self) -> Result<(), PullError> {
        self.file
            .set_len(0)
            .await
            .map_err(|source| self.io_error(source))?;
        self.file
            .rewind()
            .await
            .map_err(|source| self.io_error(source))?;
        self.hasher = Context::new(&SHA256);
        self.received = 0;
        Ok(())
    }

    /// Receives the rest of the file and checks the whole of it.
    async fn complete<Source: RangeSource>(
        &mut self,
        source: &Source,
        pinned: &PinnedFile,
        admission: Option<(&Admission<'_>, u64)>,
        progress: &mut dyn Progress,
    ) -> Result<GgufHeader, PullError> {
        let mut look = HeaderLook {
            admission,
            at_bytes: FIRST_HEADER_LOOK_BYTES,
        };
        progress.advanced(self.received, pinned.size);
        look.when_due(self, pinned.size).await?;
        self.receive_all(source, pinned, &mut look, progress)
            .await?;
        self.file
            .sync_all()
            .await
            .map_err(|source| self.io_error(source))?;
        let actual = self.digest();
        if actual != pinned.sha256 {
            return Err(PullError::Digest {
                expected: pinned.sha256.clone(),
                actual,
            });
        }
        let header = self.read_header(pinned.size).await?;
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
        pinned: &PinnedFile,
        look: &mut HeaderLook<'_>,
        progress: &mut dyn Progress,
    ) -> Result<(), PullError> {
        let mut idle_attempts = 0;
        let mut brought_bytes = false;
        while self.received < pinned.size {
            let before = self.received;
            let error = match self.receive(source, pinned, look, progress).await {
                Ok(()) if self.received == pinned.size => return Ok(()),
                Ok(()) => {
                    return Err(PullError::Size {
                        expected: pinned.size,
                        actual: self.received,
                    });
                }
                Err(error) => error,
            };
            if self.received != before {
                brought_bytes = true;
                idle_attempts = 0;
            }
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

    /// Receives over one connection until its body ends.
    async fn receive<Source: RangeSource>(
        &mut self,
        source: &Source,
        pinned: &PinnedFile,
        look: &mut HeaderLook<'_>,
        progress: &mut dyn Progress,
    ) -> Result<(), PullError> {
        let answer = source.open(pinned, self.received).await?;
        if answer.starts_at != self.received {
            self.start_over().await?;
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
            let received = self.received + data.len() as u64;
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
            self.hasher.update(data);
            self.received = received;
            progress.advanced(self.received, pinned.size);
            look.when_due(self, pinned.size).await?;
        }
        self.flush().await
    }

    /// Reads the header from the start of the file and returns to its end.
    /// The lock belongs to the open file, so on Windows a second opening of
    /// it could not read; this reads through the same one.
    async fn read_header(&mut self, file_bytes: u64) -> Result<GgufHeader, PullError> {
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

/// The one look at a model's header while its file still arrives (PFR-2).
struct HeaderLook<'a> {
    /// `None` once the admission was asked, or for a file that needs none.
    admission: Option<(&'a Admission<'a>, u64)>,
    at_bytes: u64,
}

impl HeaderLook<'_> {
    async fn when_due(
        &mut self,
        unfinished: &mut Unfinished,
        file_bytes: u64,
    ) -> Result<(), PullError> {
        if self.admission.is_none() || unfinished.received < self.at_bytes {
            return Ok(());
        }
        while self.at_bytes <= unfinished.received {
            self.at_bytes = self.at_bytes.saturating_mul(2);
        }
        match unfinished.read_header(file_bytes).await {
            Ok(header) => self.ask(&header),
            Err(PullError::Header(GgufError::Io(error)))
                if error.kind() == ErrorKind::UnexpectedEof =>
            {
                Ok(())
            }
            Err(error) => Err(error),
        }
    }

    fn ask(&mut self, header: &GgufHeader) -> Result<(), PullError> {
        match self.admission.take() {
            Some((admits, further_bytes)) => {
                admits(header, further_bytes).map_err(PullError::DoesNotFit)
            }
            None => Ok(()),
        }
    }
}

fn to_lower_hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

#[cfg(test)]
#[path = "fetch_tests.rs"]
mod tests;
