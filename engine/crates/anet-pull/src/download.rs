use crate::fetch::{Admission, RangeSource, fetch_file, is_about_the_file};
use crate::https::HttpsClient;
use crate::unfinished::Target;
use crate::{PinnedFile, PullError, ResolvedModel};
use anet_gguf::GgufHeader;
use std::path::{Path, PathBuf};
use std::time::Duration;

/// Told how far a download has come, for a progress line.
pub trait Progress {
    fn advanced(&mut self, received: u64, total: u64);
    /// The connection failed, and is opened again after `wait` (PFR-5).
    fn interrupted(&mut self, error: &PullError, wait: Duration);
}

/// Downloads a model's pinned files into `staging` in order, one or every
/// part of a split model, and returns the checked files' paths in the same
/// order. `progress` is told of the bytes of every file together. Each file
/// is checked as it arrives; once all have, their headers are checked as one
/// model's parts (specs/0154, SPL-9). When any check fails, the files this
/// call already checked are removed, so nothing of the model is handed on;
/// when the line, the disk or the hub fails, they stay for the next pull
/// (specs/0161, PFR-6).
/// `admission` decides on the first file's header, which names the model,
/// whether the rest is downloaded (specs/0161, PFR-2).
pub async fn download(
    client: &HttpsClient,
    files: &[PinnedFile],
    staging: &Path,
    admission: &Admission<'_>,
    progress: &mut dyn Progress,
) -> Result<Vec<PathBuf>, PullError> {
    download_from(client, files, staging, admission, progress).await
}

async fn download_from<Source: RangeSource>(
    source: &Source,
    files: &[PinnedFile],
    staging: &Path,
    admission: &Admission<'_>,
    progress: &mut dyn Progress,
) -> Result<Vec<PathBuf>, PullError> {
    let total = total_size(files)?;
    let mut downloaded: Vec<(PathBuf, GgufHeader)> = Vec::with_capacity(files.len());
    let mut before: u64 = 0;
    for (index, pinned) in files.iter().enumerate() {
        let further_bytes = total - before - pinned.size;
        let asks = (index == 0).then_some((admission, further_bytes));
        let mut across = AcrossFiles {
            whole: &mut *progress,
            before,
            total,
        };
        match fetch_file(source, &Target::whole(pinned), staging, asks, &mut across).await {
            Ok(file) => downloaded.push((file.path, file.header)),
            Err(error) if is_about_the_file(&error) => {
                let checked = downloaded.into_iter().map(|(path, _)| path).collect();
                return Err(remove_after_failure(error, checked).await);
            }
            Err(error) => return Err(error),
        }
        before += pinned.size;
    }
    check_set(downloaded).await
}

/// A model that is published in raw pieces, joined into its one file.
#[derive(Debug)]
pub struct JoinedModel {
    pub path: PathBuf,
    /// The file's own SHA-256, which the hub does not publish.
    pub sha256: String,
}

/// Downloads the raw pieces of one GGUF file in order into one file in
/// `staging` (specs/0178, WPM-10). Each piece is checked against its own
/// digest when its last byte arrives, and the file's header as a whole
/// model's. `admission` and `progress` are as for `download`.
pub async fn download_joined(
    client: &HttpsClient,
    pieces: &[PinnedFile],
    staging: &Path,
    admission: &Admission<'_>,
    progress: &mut dyn Progress,
) -> Result<JoinedModel, PullError> {
    join_from(client, pieces, staging, admission, progress).await
}

async fn join_from<Source: RangeSource>(
    source: &Source,
    pieces: &[PinnedFile],
    staging: &Path,
    admission: &Admission<'_>,
    progress: &mut dyn Progress,
) -> Result<JoinedModel, PullError> {
    let target = Target::joined(pieces)?;
    let joined = fetch_file(source, &target, staging, Some((admission, 0)), progress).await?;
    check_set(vec![(joined.path.clone(), joined.header)]).await?;
    Ok(JoinedModel {
        path: joined.path,
        sha256: joined.sha256,
    })
}

/// The bytes that an earlier pull left of the model's files in `staging`,
/// which this one does not download again.
pub fn already_here(model: &ResolvedModel, staging: &Path) -> Result<u64, PullError> {
    let targets = if model.are_pieces {
        vec![Target::joined(&model.files)?]
    } else {
        model.files.iter().map(Target::whole).collect()
    };
    let mut here: u64 = 0;
    for target in targets {
        for ending in ["partial", "gguf"] {
            let path = staging.join(format!("{}.{ending}", target.key));
            match std::fs::metadata(&path) {
                Ok(metadata) => here = here.saturating_add(metadata.len().min(target.size)),
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                Err(source) => return Err(PullError::Io { path, source }),
            }
        }
    }
    Ok(here)
}

/// The bytes of every file together, refused when there is no file, two
/// files share a digest (they would share a staging name) or the sizes add
/// up past what a `u64` counts.
pub(crate) fn total_size(files: &[PinnedFile]) -> Result<u64, PullError> {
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

    fn interrupted(&mut self, error: &PullError, wait: Duration) {
        self.whole.interrupted(error, wait);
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

#[cfg(test)]
#[path = "joined_tests.rs"]
mod joined_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::DigestSource;
    use crate::https::RangeAnswer;
    use crate::test_files::{gguf, pinned_as};
    use anet_gguf::split::SplitError;
    use bytes::Bytes;
    use http_body_util::Full;
    use std::sync::Mutex;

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

    /// SPL-12: published sets often hold the metadata alone in the first
    /// part, which then ends without padding.
    #[tokio::test]
    async fn a_first_part_with_the_metadata_alone_passes_with_its_set() {
        let metadata_only = gguf(Some((0, 3, 4)), &[]);
        assert_ne!(metadata_only.len() % 32, 0);
        let folder = tempfile::tempdir().unwrap();
        let parts = downloaded(
            folder.path(),
            &[
                metadata_only,
                gguf(Some((1, 3, 4)), &["a", "b"]),
                gguf(Some((2, 3, 4)), &["c", "d"]),
            ],
        );
        assert_eq!(check_set(parts).await.unwrap().len(), 3);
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

    /// The parts of a model, of which the last answers with `failure` as
    /// long as one is set.
    struct Hub {
        parts: Vec<Vec<u8>>,
        failure: Mutex<Option<fn() -> PullError>>,
        served: Mutex<Vec<String>>,
    }

    impl RangeSource for Hub {
        type Body = Full<Bytes>;

        async fn open(
            &self,
            pinned: &PinnedFile,
            from: u64,
        ) -> Result<RangeAnswer<Full<Bytes>>, PullError> {
            let part = self
                .parts
                .iter()
                .position(|part| pinned_as(part).sha256 == pinned.sha256)
                .unwrap();
            if let Some(failure) = *self.failure.lock().unwrap()
                && part + 1 == self.parts.len()
            {
                return Err(failure());
            }
            self.served.lock().unwrap().push(pinned.sha256.clone());
            Ok(RangeAnswer {
                starts_at: from,
                body: Full::new(Bytes::copy_from_slice(
                    &self.parts[part][usize::try_from(from).unwrap()..],
                )),
            })
        }
    }

    /// specs/0161 PFR-6: a line, a disk or a hub that fails at a later part
    /// costs none of the finished ones, and a wrong part costs them all.
    #[tokio::test]
    async fn finished_parts_wait_for_the_next_pull_unless_a_part_is_wrong() {
        let hub = Hub {
            parts: three_parts(),
            failure: Mutex::new(None),
            served: Mutex::new(Vec::new()),
        };
        let files: Vec<PinnedFile> = hub.parts.iter().map(|part| pinned_as(part)).collect();
        let staging = tempfile::tempdir().unwrap();
        let pull = || async {
            let mut told = Recorded(Vec::new());
            download_from(&hub, &files, staging.path(), &|_, _| Ok(()), &mut told).await
        };
        let finished = || std::fs::read_dir(staging.path()).unwrap().count();
        let harmless: [fn() -> PullError; 3] = [
            || PullError::Connection {
                host: "o".to_string(),
                reason: "gone".to_string(),
            },
            || PullError::Io {
                path: PathBuf::from("full"),
                source: std::io::ErrorKind::StorageFull.into(),
            },
            || PullError::Status {
                url: "o".to_string(),
                status: 403,
            },
        ];
        for failure in harmless {
            *hub.failure.lock().unwrap() = Some(failure);
            pull().await.unwrap_err();
            let checked = files[..2].iter().all(|file| {
                staging
                    .path()
                    .join(format!("{}.gguf", file.sha256))
                    .exists()
            });
            assert!(checked);
        }
        *hub.failure.lock().unwrap() = None;
        assert_eq!(pull().await.unwrap().len(), 3);
        let each_once: Vec<String> = files.iter().map(|file| file.sha256.clone()).collect();
        assert_eq!(*hub.served.lock().unwrap(), each_once);

        std::fs::remove_file(staging.path().join(format!("{}.gguf", files[2].sha256))).unwrap();
        *hub.failure.lock().unwrap() = Some(|| PullError::Size {
            expected: 2,
            actual: 1,
        });
        pull().await.unwrap_err();
        assert_eq!(finished(), 0);
    }

    struct Recorded(Vec<(u64, u64)>);

    impl Progress for Recorded {
        fn advanced(&mut self, received: u64, total: u64) {
            self.0.push((received, total));
        }

        fn interrupted(&mut self, error: &PullError, _wait: Duration) {
            panic!("{error}");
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
}
