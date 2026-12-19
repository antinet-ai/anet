use crate::https::{HttpsClient, IDLE_TIMEOUT, check_status};
use crate::{PinnedFile, PullError};
use aws_lc_rs::digest::{Context, SHA256};
use http_body_util::BodyExt;
use std::path::{Path, PathBuf};
use tokio::io::AsyncWriteExt;

/// Told how far a download has come, for a progress line.
pub trait Progress {
    fn advanced(&mut self, received: u64, total: u64);
}

/// Downloads `pinned` into `staging`, hashing while it writes so the file
/// is never read twice (TWI-5), and returns the checked file's path. The
/// file is refused, and left only under its `.partial` name, when its size,
/// SHA-256 or GGUF header is wrong; the next pull of it starts that file
/// over.
pub async fn download(
    client: &HttpsClient,
    pinned: &PinnedFile,
    staging: &Path,
    progress: &mut dyn Progress,
) -> Result<PathBuf, PullError> {
    let url = pinned.download_url();
    let response = client.get(&url).await?;
    check_status(&response, &url, &pinned.repository)?;

    let partial = staging.join(format!("{}.partial", pinned.sha256));
    let io_error = |path: &Path| {
        let path = path.to_path_buf();
        move |source| PullError::Io { path, source }
    };
    let mut file = tokio::fs::File::create(&partial)
        .await
        .map_err(io_error(&partial))?;
    let mut hasher = Context::new(&SHA256);
    let mut received: u64 = 0;
    let mut body = response.into_body();
    loop {
        let frame = tokio::time::timeout(IDLE_TIMEOUT, body.frame())
            .await
            .map_err(|_| PullError::Stalled {
                host: url.clone(),
                seconds: IDLE_TIMEOUT.as_secs(),
            })?;
        let Some(frame) = frame else { break };
        let frame = frame.map_err(|error| PullError::Connection {
            host: url.clone(),
            reason: error.to_string(),
        })?;
        let Some(data) = frame.data_ref() else {
            continue;
        };
        received += data.len() as u64;
        if received > pinned.size {
            return Err(PullError::Size {
                expected: pinned.size,
                actual: received,
            });
        }
        hasher.update(data);
        file.write_all(data).await.map_err(io_error(&partial))?;
        progress.advanced(received, pinned.size);
    }
    file.flush().await.map_err(io_error(&partial))?;
    file.sync_all().await.map_err(io_error(&partial))?;
    drop(file);

    if received != pinned.size {
        return Err(PullError::Size {
            expected: pinned.size,
            actual: received,
        });
    }
    let actual = to_lower_hex(hasher.finish().as_ref());
    if actual != pinned.sha256 {
        return Err(PullError::Digest {
            expected: pinned.sha256.clone(),
            actual,
        });
    }
    anet_gguf::read(&partial)?;

    let checked = staging.join(format!("{}.gguf", pinned.sha256));
    tokio::fs::rename(&partial, &checked)
        .await
        .map_err(io_error(&checked))?;
    Ok(checked)
}

fn to_lower_hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn digests_print_as_lower_hex() {
        let digest = aws_lc_rs::digest::digest(&SHA256, b"");
        assert_eq!(
            to_lower_hex(digest.as_ref()),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
    }
}
