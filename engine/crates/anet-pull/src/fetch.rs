//! One file of a model, from its first byte or from where an earlier pull
//! stopped, checked as a whole before it is handed on (specs/0161).

use crate::https::{HttpsClient, RangeAnswer};
use crate::unfinished::{Target, Unfinished};
use crate::{PinnedFile, Progress, PullError};
use anet_gguf::GgufHeader;
use bytes::Bytes;
use hyper::body::Body;
use std::fmt::Display;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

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

    /// At most `bytes` of the file from byte `from`, or the whole file where
    /// the source gives no such part, as this one does unless it says
    /// otherwise.
    async fn open_part(
        &self,
        pinned: &PinnedFile,
        _from: u64,
        _bytes: u64,
    ) -> Result<RangeAnswer<Self::Body>, PullError> {
        self.open(pinned, 0).await
    }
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

    async fn open_part(
        &self,
        pinned: &PinnedFile,
        from: u64,
        bytes: u64,
    ) -> Result<RangeAnswer<Self::Body>, PullError> {
        self.get_part(
            &pinned.download_url(),
            &pinned.repository,
            from,
            bytes,
            pinned.size,
        )
        .await
    }
}

/// A checked file in the staging folder.
#[derive(Debug)]
pub(crate) struct Fetched {
    pub(crate) path: PathBuf,
    pub(crate) header: GgufHeader,
    pub(crate) sha256: String,
}

/// Fetches `target` into `staging`. The bytes are hashed as they arrive, so
/// the file is read again only where an earlier pull left a part of it.
pub(crate) async fn fetch_file<Source: RangeSource>(
    source: &Source,
    target: &Target<'_>,
    staging: &Path,
    progress: &mut dyn Progress,
) -> Result<Fetched, PullError> {
    let checked = staging.join(format!("{}.gguf", target.key));
    if let Some(finished) = finished_earlier(&checked, target).await? {
        progress.advanced(target.size, target.size);
        return Ok(finished);
    }
    let mut unfinished = Unfinished::open(staging, target).await?;
    match unfinished.complete(source, progress).await {
        Ok(header) => {
            let partial = unfinished.path.clone();
            let sha256 = unfinished.digest();
            drop(unfinished);
            tokio::fs::rename(&partial, &checked)
                .await
                .map_err(|source| PullError::Io {
                    path: checked.clone(),
                    source,
                })?;
            Ok(Fetched {
                path: checked,
                header,
                sha256,
            })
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

/// The file an earlier pull finished and did not hand on, once it is hashed
/// again; `None` where there is none or it changed since, in which case it
/// is removed.
async fn finished_earlier(
    checked: &Path,
    target: &Target<'_>,
) -> Result<Option<Fetched>, PullError> {
    let failed = |source| PullError::Io {
        path: checked.to_path_buf(),
        source,
    };
    let file = match tokio::fs::File::open(checked).await {
        Ok(file) => file,
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(failed(error)),
    };
    let length = file.metadata().await.map_err(failed)?.len();
    let mut finished = Unfinished::of(checked.to_path_buf(), file, target);
    if length == target.size && finished.hash_what_is_there().await? && finished.is_complete() {
        return Ok(Some(Fetched {
            path: checked.to_path_buf(),
            header: finished.read_header(target.size).await?,
            sha256: finished.digest(),
        }));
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
        PullError::Size { .. } | PullError::Digest { .. } | PullError::Header(_)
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

#[cfg(test)]
#[path = "fetch_tests.rs"]
pub(crate) mod tests;
