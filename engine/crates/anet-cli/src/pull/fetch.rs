//! Downloads with a progress line on stderr (specs/0153, TCH-25).

use crate::{CliError, io_error};
use anet_pull::{Admission, HttpsClient, JoinedModel, PinnedFile, Progress, PullError};
use std::path::{Path, PathBuf};
use std::time::Duration;

struct Bar {
    progress: crate::screen::DownloadProgress<std::io::Stderr>,
}

impl Bar {
    fn new(label: &str) -> Self {
        Self {
            progress: crate::screen::DownloadProgress::new(
                std::io::stderr(),
                crate::screen::Output::of_stderr(),
                label,
                crate::screen::stdout_columns(),
            ),
        }
    }

    fn end<Downloaded>(
        mut self,
        downloaded: Result<Downloaded, PullError>,
    ) -> Result<Downloaded, CliError> {
        self.progress
            .finish()
            .map_err(io_error("write to", Path::new("stderr")))?;
        Ok(downloaded?)
    }
}

impl Progress for Bar {
    fn advanced(&mut self, received: u64, total: u64) {
        // The download cannot be failed from here; a progress line that
        // cannot be written leaves the download itself unharmed.
        let _ = self.progress.advanced(received, total);
    }

    fn interrupted(&mut self, error: &PullError, wait: Duration) {
        // As above: a note that cannot be written does not end the download.
        let _ = self.progress.finish();
        eprintln!("anet: {error}; trying again in {} s", wait.as_secs());
    }
}

/// Downloads `files` as one model with a progress line called `label`.
pub(super) async fn files(
    https: &HttpsClient,
    files: &[PinnedFile],
    staging: &Path,
    label: &str,
    admission: &Admission<'_>,
) -> Result<Vec<PathBuf>, CliError> {
    let mut bar = Bar::new(label);
    let downloaded = anet_pull::download(https, files, staging, admission, &mut bar).await;
    bar.end(downloaded)
}

/// As `files`, for the raw pieces of one file.
pub(super) async fn joined(
    https: &HttpsClient,
    pieces: &[PinnedFile],
    staging: &Path,
    label: &str,
    admission: &Admission<'_>,
) -> Result<JoinedModel, CliError> {
    let mut bar = Bar::new(label);
    let downloaded = anet_pull::download_joined(https, pieces, staging, admission, &mut bar).await;
    bar.end(downloaded)
}
