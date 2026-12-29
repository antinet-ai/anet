//! The files of a pulled model: as they are published, and as the service
//! is told of them. A model that is published in raw pieces is one file
//! here (specs/0178, WPM-8 to WPM-13).

use super::companion::FetchedCompanion;
use super::fetch;
use crate::pull::companion::Kind;
use crate::{CliError, io_error};
use anet_client::{ModelSource, ModelSourcePart, ModelSourcePiece};
use anet_gguf::GgufHeader;
use anet_pull::{DigestSource, HttpsClient, PinnedFile, ResolvedModel};
use serde_json::Value;
use std::path::{Path, PathBuf};

/// The files a reference stands for, and what is known of the one that
/// pieces are joined into.
pub(super) struct ModelFiles<'a> {
    pub(super) published: &'a ResolvedModel,
    /// The joined file's own SHA-256, once it was here.
    joined_sha256: Option<String>,
}

impl<'a> ModelFiles<'a> {
    /// `staging` holds the notes of the joined files that were stored.
    pub(super) fn of(published: &'a ResolvedModel, staging: &Path) -> Result<Self, CliError> {
        let joined_sha256 = if published.are_pieces {
            noted_digest(&note_path(published, staging))?
        } else {
            None
        };
        Ok(Self {
            published,
            joined_sha256,
        })
    }

    pub(super) fn first(&self) -> Result<&'a PinnedFile, CliError> {
        self.published
            .files
            .first()
            .ok_or_else(|| CliError::Failed("the model resolved to no file".to_string()))
    }

    pub(super) fn bytes(&self) -> u64 {
        self.published
            .files
            .iter()
            .fold(0, |total, file| total.saturating_add(file.size))
    }

    /// The SHA-256 of each file as the store lists it; none for a joined
    /// file that was never here.
    fn digests(&self) -> Option<Vec<&str>> {
        if self.published.are_pieces {
            return self.joined_sha256.as_deref().map(|digest| vec![digest]);
        }
        let files = &self.published.files;
        Some(files.iter().map(|file| file.sha256.as_str()).collect())
    }

    /// Whether the listed model is `name` made from exactly the files a pull
    /// would fetch (specs/0161, PFR-9).
    pub(super) fn are_of(&self, model: &Value, name: &str) -> bool {
        let (Some(stored), Some(files)) = (model["files"].as_array(), self.digests()) else {
            return false;
        };
        model["id"] == name
            && stored.len() == files.len()
            && stored.iter().zip(files).all(|(stored, file)| {
                stored
                    .as_str()
                    .is_some_and(|digest| digest.eq_ignore_ascii_case(file))
            })
    }

    /// The headers of the model's files in order, read without the rest;
    /// none where the first raw piece shows none.
    pub(super) async fn headers(
        &self,
        https: &HttpsClient,
    ) -> Result<Option<Vec<GgufHeader>>, CliError> {
        let files = &self.published.files;
        if self.published.are_pieces {
            let header = anet_pull::read_joined_header(https, files).await?;
            return Ok(header.map(|header| vec![header]));
        }
        Ok(Some(anet_pull::read_headers(https, files).await?))
    }

    /// Downloads the model and answers with its files in order.
    pub(super) async fn fetch(
        &mut self,
        https: &HttpsClient,
        staging: &Path,
        label: &str,
    ) -> Result<Vec<PathBuf>, CliError> {
        let files = &self.published.files;
        if !self.published.are_pieces {
            return fetch::files(https, files, staging, label).await;
        }
        let joined = fetch::joined(https, files, staging, label).await?;
        self.joined_sha256 = Some(joined.sha256);
        Ok(vec![joined.path])
    }

    /// WPM-13: the digest a later pull of the same pieces finds the stored
    /// model by.
    pub(super) fn note_stored(&self, staging: &Path) -> Result<(), CliError> {
        if !self.published.are_pieces {
            return Ok(());
        }
        let path = note_path(self.published, staging);
        std::fs::write(&path, self.joined_digest()?).map_err(io_error("write", &path))
    }

    fn joined_digest(&self) -> Result<&str, CliError> {
        self.joined_sha256
            .as_deref()
            .ok_or_else(|| CliError::Failed("the model's pieces were not joined".to_string()))
    }

    /// Where the files, and the one that goes with them, came from.
    pub(super) fn source(
        &self,
        companion: Option<&FetchedCompanion>,
    ) -> Result<ModelSource, CliError> {
        let first = self.first()?;
        let files = &self.published.files;
        let part = |file: &PinnedFile| ModelSourcePart {
            url: file.download_url(),
            sha256: file.sha256.clone(),
        };
        let (sha256, parts, pieces) = if self.published.are_pieces {
            let pieces = files.iter().map(|piece| ModelSourcePiece {
                url: piece.download_url(),
                sha256: piece.sha256.clone(),
                size: piece.size,
            });
            (
                self.joined_digest()?.to_string(),
                Vec::new(),
                pieces.collect(),
            )
        } else {
            let further = files[1..].iter().map(part).collect();
            (first.sha256.clone(), further, Vec::new())
        };
        let named = |kind| {
            companion
                .filter(|companion| companion.kind == kind)
                .map(|companion| part(&companion.pinned))
        };
        Ok(ModelSource {
            url: first.download_url(),
            sha256,
            digest_source: match first.digest_source {
                DigestSource::SignedCatalog => "signed-catalog",
                DigestSource::Publisher => "publisher",
            }
            .to_string(),
            licence: first.licence.clone(),
            parts,
            drafter: named(Kind::Drafter),
            projector: named(Kind::Projector),
            pieces,
        })
    }
}

fn note_path(published: &ResolvedModel, staging: &Path) -> PathBuf {
    staging.join(format!(
        "{}.sha256",
        anet_pull::joined_key(&published.files)
    ))
}

fn noted_digest(note: &Path) -> Result<Option<String>, CliError> {
    match std::fs::read_to_string(note) {
        Ok(digest) => Ok(Some(digest)),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(source) => Err(io_error("read", note)(source)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pull::tests::file;
    use anet_pull::PublishedProjector;
    use serde_json::json;

    fn published(digests: &[&str], are_pieces: bool) -> ResolvedModel {
        let files = digests.iter().enumerate().map(|(index, digit)| PinnedFile {
            file: format!("m.gguf.part{}of{}", index + 1, digests.len()),
            sha256: digit.repeat(64),
            ..file(10 + index as u64)
        });
        ResolvedModel {
            files: files.collect(),
            are_pieces,
            projector: PublishedProjector::None,
        }
    }

    /// PFR-9: the same name with other files is another build of the model.
    #[test]
    fn a_stored_model_is_told_by_name_and_files() {
        let staging = anet_test_support::private_temp_dir();
        let resolved = published(&["a", "b"], false);
        let files = ModelFiles::of(&resolved, staging.path()).unwrap();
        let (a, b) = ("a".repeat(64), "b".repeat(64));
        let listed = |id: &str, files: Value| json!({ "id": id, "files": files });
        assert!(files.are_of(&listed("m", json!([a, b])), "m"));
        assert!(!files.are_of(&listed("n", json!([a, b])), "m"));
        assert!(!files.are_of(&listed("m", json!([a])), "m"));
        assert!(!files.are_of(&listed("m", json!([b, a])), "m"));
        assert!(!files.are_of(&json!({ "id": "m" }), "m"));
    }

    /// WPM-13: only the note tells what the stored file of these pieces is.
    #[test]
    fn a_joined_model_is_known_again_by_the_note_of_its_digest() {
        let staging = anet_test_support::private_temp_dir();
        let resolved = published(&["a", "b"], true);
        let whole = "c".repeat(64);
        let stored = json!({ "id": "m", "files": [whole] });
        let mut files = ModelFiles::of(&resolved, staging.path()).unwrap();
        assert!(!files.are_of(&stored, "m"));
        assert!(files.source(None).is_err());
        files.joined_sha256 = Some(whole.clone());
        files.note_stored(staging.path()).unwrap();

        let again = ModelFiles::of(&resolved, staging.path()).unwrap();
        assert!(again.are_of(&stored, "m"));
        let other = published(&["a", "d"], true);
        let other = ModelFiles::of(&other, staging.path()).unwrap();
        assert!(!other.are_of(&stored, "m"));
    }

    /// WPM-12: the whole file's digest, and each piece with its own.
    #[test]
    fn a_joined_models_source_names_every_piece() {
        let staging = anet_test_support::private_temp_dir();
        let resolved = published(&["a", "b"], true);
        let mut files = ModelFiles::of(&resolved, staging.path()).unwrap();
        files.joined_sha256 = Some("c".repeat(64));
        let source = files.source(None).unwrap();
        assert_eq!(source.sha256, "c".repeat(64));
        assert!(source.parts.is_empty());
        let pieces: Vec<_> = source
            .pieces
            .iter()
            .map(|piece| (piece.sha256.clone(), piece.size))
            .collect();
        assert_eq!(pieces, [("a".repeat(64), 10), ("b".repeat(64), 11)]);
        assert!(source.pieces[1].url.ends_with("/m.gguf.part2of2"));
    }
}
