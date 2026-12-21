use crate::https::{HttpsClient, IDLE_TIMEOUT, check_status};
use crate::{PinnedFile, PullError};
use anet_gguf::GgufHeader;
use aws_lc_rs::digest::{Context, SHA256};
use http_body_util::BodyExt;
use std::path::{Path, PathBuf};
use tokio::io::AsyncWriteExt;

/// Told how far a download has come, for a progress line.
pub trait Progress {
    fn advanced(&mut self, received: u64, total: u64);
}

/// Downloads a model's pinned files into `staging` in order, one or every
/// part of a split model, and returns the checked files' paths in the same
/// order. `progress` is told of the bytes of every file together. Each file
/// is checked as it arrives; once all have, their headers are checked as one
/// model's parts (specs/0154, SPL-9). When any check fails, the files this
/// call already checked are removed, so nothing of the model is handed on.
pub async fn download(
    client: &HttpsClient,
    files: &[PinnedFile],
    staging: &Path,
    progress: &mut dyn Progress,
) -> Result<Vec<PathBuf>, PullError> {
    let total = total_size(files)?;
    let mut downloaded: Vec<(PathBuf, GgufHeader)> = Vec::with_capacity(files.len());
    let mut before: u64 = 0;
    for pinned in files {
        let mut across = AcrossFiles {
            whole: &mut *progress,
            before,
            total,
        };
        match download_file(client, pinned, staging, &mut across).await {
            Ok(file) => downloaded.push(file),
            Err(error) => {
                let checked = downloaded.into_iter().map(|(path, _)| path).collect();
                return Err(remove_after_failure(error, checked).await);
            }
        }
        before += pinned.size;
    }
    check_set(downloaded).await
}

/// The bytes of every file together, refused when there is no file, two
/// files share a digest (they would share a staging name) or the sizes add
/// up past what a `u64` counts.
fn total_size(files: &[PinnedFile]) -> Result<u64, PullError> {
    let Some(first) = files.first() else {
        return Err(PullError::NoSuchFile("no file to download".to_string()));
    };
    let malformed = |reason: String| PullError::Listing {
        repository: first.repository.clone(),
        reason,
    };
    let mut digests = std::collections::HashSet::new();
    let mut total: u64 = 0;
    for pinned in files {
        if !digests.insert(pinned.sha256.as_str()) {
            return Err(malformed(format!(
                "{} has the same SHA-256 as another part",
                pinned.file
            )));
        }
        total = total
            .checked_add(pinned.size)
            .ok_or_else(|| malformed("the parts' sizes add up past 2^64 bytes".to_string()))?;
    }
    Ok(total)
}

/// One file's progress as a share of every file's.
struct AcrossFiles<'progress> {
    whole: &'progress mut dyn Progress,
    before: u64,
    total: u64,
}

impl Progress for AcrossFiles<'_> {
    fn advanced(&mut self, received: u64, _file_total: u64) {
        self.whole.advanced(self.before + received, self.total);
    }
}

/// Checks the downloaded headers as one model's parts in order, as the
/// service and the runtime will; a model in one file is a set of one, which
/// refuses a lone first part of a split model. A refused set is removed.
async fn check_set(downloaded: Vec<(PathBuf, GgufHeader)>) -> Result<Vec<PathBuf>, PullError> {
    let (paths, headers): (Vec<PathBuf>, Vec<GgufHeader>) = downloaded.into_iter().unzip();
    match anet_gguf::split::merge_split_parts(headers) {
        Ok(_) => Ok(paths),
        Err(error) => Err(remove_after_failure(PullError::Split(error), paths).await),
    }
}

/// Removes every checked file of a failed pull and answers with the failure;
/// a file that cannot be removed is named beside it.
async fn remove_after_failure(cause: PullError, checked: Vec<PathBuf>) -> PullError {
    let mut not_removed = None;
    for path in checked {
        if let Err(source) = tokio::fs::remove_file(&path).await
            && not_removed.is_none()
        {
            not_removed = Some((path, source));
        }
    }
    match not_removed {
        None => cause,
        Some((path, source)) => PullError::Cleanup {
            cause: Box::new(cause),
            path,
            source,
        },
    }
}

/// Downloads `pinned` into `staging`, hashing while it writes so the file
/// is never read twice (TWI-5), and returns the checked file's path and its
/// header. The file is refused, and left only under its `.partial` name,
/// when its size, SHA-256 or GGUF header is wrong; the next pull of it
/// starts that file over. A later part of a split model has a header like
/// any other file's, with its tensors but none of the model's metadata.
async fn download_file(
    client: &HttpsClient,
    pinned: &PinnedFile,
    staging: &Path,
    progress: &mut dyn Progress,
) -> Result<(PathBuf, GgufHeader), PullError> {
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
    let header = anet_gguf::read(&partial)?;

    let checked = staging.join(format!("{}.gguf", pinned.sha256));
    tokio::fs::rename(&partial, &checked)
        .await
        .map_err(io_error(&checked))?;
    Ok((checked, header))
}

fn to_lower_hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::DigestSource;
    use anet_gguf::split::SplitError;

    /// A small GGUF file as a split writer makes one: `split.no`,
    /// `split.count`, and on the first part `split.tensors.count`, then
    /// tensors of four f32 values each, but no model metadata.
    fn gguf(split: Option<(u16, u16, i32)>, tensors: &[&str]) -> Vec<u8> {
        fn string(out: &mut Vec<u8>, text: &str) {
            out.extend_from_slice(&(text.len() as u64).to_le_bytes());
            out.extend_from_slice(text.as_bytes());
        }
        let mut key_values = Vec::new();
        let mut key_value_count: u64 = 0;
        if let Some((number, count, tensor_count)) = split {
            for (key, value) in [("split.no", number), ("split.count", count)] {
                string(&mut key_values, key);
                key_values.extend_from_slice(&2u32.to_le_bytes());
                key_values.extend_from_slice(&value.to_le_bytes());
                key_value_count += 1;
            }
            if number == 0 {
                string(&mut key_values, "split.tensors.count");
                key_values.extend_from_slice(&5u32.to_le_bytes());
                key_values.extend_from_slice(&tensor_count.to_le_bytes());
                key_value_count += 1;
            }
        }
        let mut out = b"GGUF".to_vec();
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&key_value_count.to_le_bytes());
        out.extend_from_slice(&key_values);
        for (index, name) in tensors.iter().enumerate() {
            string(&mut out, name);
            out.extend_from_slice(&1u32.to_le_bytes());
            out.extend_from_slice(&4u64.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&(index as u64 * 32).to_le_bytes());
        }
        let data_offset = out.len().div_ceil(32) * 32;
        out.resize(data_offset + tensors.len() * 32, 0);
        out
    }

    /// Writes each file and reads its header as the download does.
    fn downloaded(folder: &Path, files: &[Vec<u8>]) -> Vec<(PathBuf, GgufHeader)> {
        files
            .iter()
            .enumerate()
            .map(|(index, bytes)| {
                let path = folder.join(format!("{index}.gguf"));
                std::fs::write(&path, bytes).unwrap();
                let header = anet_gguf::read(&path).unwrap();
                (path, header)
            })
            .collect()
    }

    fn three_parts() -> Vec<Vec<u8>> {
        vec![
            gguf(Some((0, 3, 6)), &["a", "b"]),
            gguf(Some((1, 3, 6)), &["c", "d"]),
            gguf(Some((2, 3, 6)), &["e", "f"]),
        ]
    }

    fn pinned(file: &str, digit: char, size: u64) -> PinnedFile {
        PinnedFile {
            repository: "o/r".to_string(),
            revision: "0".repeat(40),
            file: file.to_string(),
            sha256: digit.to_string().repeat(64),
            size,
            licence: None,
            digest_source: DigestSource::Publisher,
        }
    }

    #[test]
    fn a_later_part_passes_the_header_check_without_model_metadata() {
        let folder = tempfile::tempdir().unwrap();
        let path = folder.path().join("part.gguf");
        std::fs::write(&path, gguf(Some((1, 3, 6)), &["c", "d"])).unwrap();
        let header = anet_gguf::read(&path).unwrap();
        assert_eq!(header.tensors.len(), 2);
        assert!(header.get("general.architecture").is_none());

        std::fs::write(&path, b"GGUF but not one").unwrap();
        assert!(anet_gguf::read(&path).is_err());
    }

    #[tokio::test]
    async fn every_part_in_order_passes_as_one_set_and_is_kept() {
        let folder = tempfile::tempdir().unwrap();
        let parts = downloaded(folder.path(), &three_parts());
        let expected: Vec<PathBuf> = parts.iter().map(|(path, _)| path.clone()).collect();
        assert_eq!(check_set(parts).await.unwrap(), expected);
        assert!(expected.iter().all(|path| path.exists()));
    }

    #[tokio::test]
    async fn a_whole_file_is_a_set_of_one() {
        let folder = tempfile::tempdir().unwrap();
        let whole = downloaded(folder.path(), &[gguf(None, &["a"])]);
        assert_eq!(check_set(whole).await.unwrap().len(), 1);
    }

    /// SPL-9: a set that is not one model's parts imports nothing, and the
    /// files this pull checked are removed.
    #[tokio::test]
    async fn a_wrong_set_is_refused_and_every_checked_file_removed() {
        let mut missing = three_parts();
        missing.remove(1);
        let mut swapped = three_parts();
        swapped.swap(1, 2);
        let mut other_set = three_parts();
        other_set[2] = gguf(Some((2, 4, 6)), &["e", "f"]);
        let mut repeated = three_parts();
        repeated[2] = gguf(Some((2, 3, 6)), &["e", "a"]);
        let cases: [(Vec<Vec<u8>>, SplitError); 5] = [
            (
                missing,
                SplitError::PartCount {
                    expected: 3,
                    given: 2,
                },
            ),
            (
                swapped,
                SplitError::OutOfOrder {
                    position: 2,
                    found: 3,
                },
            ),
            (
                other_set,
                SplitError::OtherSplitSet {
                    position: 3,
                    expected: 3,
                    found: 4,
                },
            ),
            (repeated, SplitError::DuplicateTensor("a".to_string())),
            (
                vec![gguf(Some((0, 2, 4)), &["a", "b"])],
                SplitError::PartCount {
                    expected: 2,
                    given: 1,
                },
            ),
        ];
        for (files, expected) in cases {
            let folder = tempfile::tempdir().unwrap();
            let parts = downloaded(folder.path(), &files);
            let paths: Vec<PathBuf> = parts.iter().map(|(path, _)| path.clone()).collect();
            match check_set(parts).await.unwrap_err() {
                PullError::Split(found) => assert_eq!(found, expected),
                other => panic!("{other}"),
            }
            assert!(paths.iter().all(|path| !path.exists()), "{expected}");
        }
    }

    #[tokio::test]
    async fn a_file_that_cannot_be_removed_is_named_beside_the_failure() {
        let folder = tempfile::tempdir().unwrap();
        let kept = folder.path().join("kept.gguf");
        std::fs::write(&kept, b"x").unwrap();
        let gone = folder.path().join("gone.gguf");
        let cause = PullError::Size {
            expected: 2,
            actual: 1,
        };
        let error = remove_after_failure(cause, vec![gone.clone(), kept.clone()]).await;
        assert!(!kept.exists());
        match &error {
            PullError::Cleanup { cause, path, .. } => {
                assert!(matches!(**cause, PullError::Size { .. }));
                assert_eq!(path, &gone);
            }
            other => panic!("{other}"),
        }
        assert!(
            error.to_string().contains("could not be removed"),
            "{error}"
        );
    }

    #[test]
    fn the_total_counts_every_part_and_refuses_what_cannot_be_staged() {
        assert_eq!(
            total_size(&[pinned("a.gguf", 'a', 3), pinned("b.gguf", 'b', 4)]).unwrap(),
            7
        );
        assert!(matches!(
            total_size(&[]).unwrap_err(),
            PullError::NoSuchFile(_)
        ));
        let error = total_size(&[pinned("a.gguf", 'a', 3), pinned("b.gguf", 'a', 4)])
            .unwrap_err()
            .to_string();
        assert!(error.contains("b.gguf has the same SHA-256"), "{error}");
        let error = total_size(&[pinned("a.gguf", 'a', u64::MAX), pinned("b.gguf", 'b', 1)])
            .unwrap_err()
            .to_string();
        assert!(error.contains("2^64"), "{error}");
    }

    struct Recorded(Vec<(u64, u64)>);

    impl Progress for Recorded {
        fn advanced(&mut self, received: u64, total: u64) {
            self.0.push((received, total));
        }
    }

    #[test]
    fn a_part_reports_its_bytes_as_a_share_of_the_whole_model() {
        let mut recorded = Recorded(Vec::new());
        let mut across = AcrossFiles {
            whole: &mut recorded,
            before: 100,
            total: 250,
        };
        across.advanced(50, 150);
        across.advanced(150, 150);
        assert_eq!(recorded.0, vec![(150, 250), (250, 250)]);
    }

    #[test]
    fn digests_print_as_lower_hex() {
        let digest = aws_lc_rs::digest::digest(&SHA256, b"");
        assert_eq!(
            to_lower_hex(digest.as_ref()),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
    }
}
