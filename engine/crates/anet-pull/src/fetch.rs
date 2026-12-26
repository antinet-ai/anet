//! One file of a model, from its first byte or from where an earlier pull
//! stopped, checked as a whole before it is handed on (specs/0161).

use crate::https::{HttpsClient, RangeAnswer};
use crate::unfinished::{Target, Unfinished};
use crate::{PinnedFile, Progress, PullError};
use anet_gguf::{GgufError, GgufHeader};
use bytes::Bytes;
use hyper::body::Body;
use std::fmt::Display;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

/// The header is first looked for once this much of a file is there, and
/// again each time that amount has doubled.
const FIRST_HEADER_LOOK_BYTES: u64 = 1 << 20;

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

/// A checked file in the staging folder.
#[derive(Debug)]
pub(crate) struct Fetched {
    pub(crate) path: PathBuf,
    pub(crate) header: GgufHeader,
    pub(crate) sha256: String,
}

/// Fetches `target` into `staging`. The bytes are hashed as they arrive, so
/// the file is read again only where an earlier pull left a part of it.
/// `admission` is asked as soon as the header is complete, with the bytes of
/// the files to come.
pub(crate) async fn fetch_file<Source: RangeSource>(
    source: &Source,
    target: &Target<'_>,
    staging: &Path,
    admission: Option<(&Admission<'_>, u64)>,
    progress: &mut dyn Progress,
) -> Result<Fetched, PullError> {
    let checked = staging.join(format!("{}.gguf", target.key));
    if let Some(finished) = finished_earlier(&checked, target).await? {
        progress.advanced(target.size, target.size);
        if let Some((admits, further_bytes)) = admission
            && let Err(reason) = admits(&finished.header, further_bytes)
        {
            return Err(remove_file(PullError::DoesNotFit(reason), checked).await);
        }
        return Ok(finished);
    }
    let mut unfinished = Unfinished::open(staging, target).await?;
    let look = HeaderLook {
        admission,
        at_bytes: FIRST_HEADER_LOOK_BYTES,
    };
    match unfinished.complete(source, look, progress).await {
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

/// The one look at a model's header while its file still arrives (PFR-2).
pub(crate) struct HeaderLook<'a> {
    /// `None` once the admission was asked, or for a file that needs none.
    admission: Option<(&'a Admission<'a>, u64)>,
    at_bytes: u64,
}

impl HeaderLook<'_> {
    pub(crate) async fn when_due(
        &mut self,
        unfinished: &mut Unfinished<'_>,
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
            // The first of several pieces is not checked yet, and its digest
            // says whether these are the published bytes (WPM-10).
            Err(PullError::Header(_)) if unfinished.is_in_the_first_of_several() => Ok(()),
            Err(error) => Err(error),
        }
    }

    pub(crate) fn ask(&mut self, header: &GgufHeader) -> Result<(), PullError> {
        match self.admission.take() {
            Some((admits, further_bytes)) => {
                admits(header, further_bytes).map_err(PullError::DoesNotFit)
            }
            None => Ok(()),
        }
    }
}

#[cfg(test)]
#[path = "fetch_tests.rs"]
pub(crate) mod tests;
