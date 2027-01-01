//! The service's own check of a model the `anet pull` command downloaded
//! (specs/0147, TWI-4, TWI-6, TWI-15): the command checked it before it
//! sent it, and the service checks it again on the bytes it staged, so a
//! command that was changed or skipped its check cannot put a wrong file
//! in the store. The service's digest is taken as the bytes arrive, so the
//! check reads nothing again (TWI-5). The service itself never downloads anything.

use crate::errors::ServeError;
use crate::fit::{Companions, LoadSettings, Unfit};
use anet_gguf::GgufHeader;
use anet_trust::{
    DRAFTER_FILE_NAME, FileEntry, MAX_MODEL_PARTS, ModelRole, PROJECTOR_FILE_NAME, ServeSettings,
    Sha256Digest,
};
use serde::Deserialize;
use std::path::Path;

/// Where a pulled model came from, as the command found it.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PullSource {
    /// The pinned download address, with its repository and commit.
    pub url: String,
    pub sha256: String,
    /// `signed-catalog` when the digest is from this release's catalog,
    /// `publisher` when it is the hub's own.
    pub digest_source: String,
    pub licence: Option<String>,
    /// A split model's parts after the first, in order, each with its own
    /// address and SHA-256 (specs/0154, SPL-9); `url` and `sha256` are the
    /// first part's.
    #[serde(default)]
    pub parts: Vec<PulledPart>,
    /// The drafter the catalog names for the model (specs/0174, DRM-20).
    #[serde(default)]
    pub drafter: Option<PulledPart>,
    /// The projector published for the model (specs/0178, WPM-23).
    #[serde(default)]
    pub projector: Option<PulledPart>,
    /// The raw pieces the pull joined into the model file, in order
    /// (WPM-12); `url` is the first one's, and `sha256` the joined file's.
    #[serde(default)]
    pub pieces: Vec<PulledPiece>,
}

/// One raw piece of a pulled model file.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PulledPiece {
    pub url: String,
    pub sha256: String,
    pub size: u64,
}

/// What this service takes from a pull beside whole model files, as its
/// status names it (WPM-25). It judges a model by its `headers` before the
/// files are fetched (specs/0191, MSR-13).
pub const PULL_TAKES: [&str; 3] = ["projector", "pieces", "headers"];

/// A second file that a pull brings with a chat model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Companion {
    Drafter,
    Projector,
}

impl Companion {
    pub fn file_name(self) -> &'static str {
        match self {
            Self::Drafter => DRAFTER_FILE_NAME,
            Self::Projector => PROJECTOR_FILE_NAME,
        }
    }
}

impl std::fmt::Display for Companion {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(match self {
            Self::Drafter => "drafter",
            Self::Projector => "projector",
        })
    }
}

/// One further file of a pulled model.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PulledPart {
    pub url: String,
    pub sha256: String,
}

const LOCAL_COPY: &str = "local-copy";

fn refused(reason: impl Into<String>) -> ServeError {
    ServeError::ModelImportRefused(reason.into())
}

pub fn check_allowed(source: &PullSource, settings: &ServeSettings) -> Result<(), ServeError> {
    match source.digest_source.as_str() {
        // A copy from another engine's store on this machine leaves nothing
        // to switch on: no connection was made (TWI-11).
        LOCAL_COPY if source.url.starts_with("local:") => Ok(()),
        LOCAL_COPY => Err(refused("a local copy's url starts with local:")),
        "signed-catalog" | "publisher" if !settings.allow_pull => Err(refused(
            "pulling models is off on this site; a ConfigureAdmin turns it on with serve.allow_pull",
        )),
        "signed-catalog" | "publisher"
            if !source.url.starts_with("https://")
                || source
                    .parts
                    .iter()
                    .chain(&source.drafter)
                    .chain(&source.projector)
                    .map(|part| &part.url)
                    .chain(source.pieces.iter().map(|piece| &piece.url))
                    .any(|url| !url.starts_with("https://")) =>
        {
            Err(refused("a pulled model's url is an HTTPS address"))
        }
        "signed-catalog" | "publisher" => Ok(()),
        _ => Err(refused(
            "digest_source is signed-catalog, publisher or local-copy",
        )),
    }
}

/// The SHA-256 of each of a model's weight files in order against its source.
pub fn check_digests(parts: &[Sha256Digest], source: &PullSource) -> Result<(), ServeError> {
    let expected = std::iter::once(source.sha256.as_str())
        .chain(source.parts.iter().map(|part| part.sha256.as_str()))
        .collect::<Vec<_>>();
    if expected.len() != parts.len() {
        return Err(refused(format!(
            "the pulled model's source names {} files, but the model has {}",
            expected.len(),
            parts.len()
        )));
    }
    for (index, (actual, expected)) in parts.iter().zip(&expected).enumerate() {
        let actual = actual.to_string();
        if actual != *expected {
            let which = if parts.len() == 1 {
                "the pulled model's".to_string()
            } else {
                format!("part {} of the pulled model's", index + 1)
            };
            return Err(refused(format!(
                "{which} SHA-256 is {actual}, but its source gives {expected}"
            )));
        }
    }
    Ok(())
}

/// The companion among the `staged` files against the source, which names
/// one exactly where one was sent. A copy from another engine's store may
/// come from a command that does not name its projector (WPM-23).
pub fn check_pulled_companion(
    companion: Companion,
    source: &PullSource,
    staged: &[FileEntry],
) -> Result<(), ServeError> {
    let named = match companion {
        Companion::Drafter => &source.drafter,
        Companion::Projector => &source.projector,
    };
    let staged = staged
        .iter()
        .find(|file| file.name == companion.file_name());
    let is_unnamed_copy = companion == Companion::Projector && source.digest_source == LOCAL_COPY;
    match (named, staged) {
        (None, None) => Ok(()),
        (Some(named), Some(staged)) if named.sha256 == staged.sha256.to_string() => Ok(()),
        (Some(named), Some(staged)) => Err(refused(format!(
            "the pulled {companion}'s SHA-256 is {}, but its source gives {}",
            staged.sha256, named.sha256
        ))),
        (Some(_), None) => Err(refused(format!(
            "the source names a {companion}, but none was sent"
        ))),
        (None, Some(_)) if is_unnamed_copy => Ok(()),
        (None, Some(_)) => Err(refused(format!(
            "a {companion} was sent that the source does not name"
        ))),
    }
}

/// The sizes of the raw pieces of the model file, which has `model_bytes`
/// (WPM-12); none for a file that was published whole.
pub fn piece_sizes(source: &PullSource, model_bytes: u64) -> Result<Vec<u64>, ServeError> {
    if source.pieces.is_empty() {
        return Ok(Vec::new());
    }
    if !(2..=MAX_MODEL_PARTS).contains(&source.pieces.len()) {
        return Err(refused(format!(
            "a model is joined from 2 to {MAX_MODEL_PARTS} pieces"
        )));
    }
    if !source.parts.is_empty() {
        return Err(refused("a split model's parts are not joined from pieces"));
    }
    let total = source
        .pieces
        .iter()
        .try_fold(0u64, |total, piece| total.checked_add(piece.size));
    if total != Some(model_bytes) || source.pieces.iter().any(|piece| piece.size == 0) {
        return Err(refused(format!(
            "the pieces the source names do not add up to the model's {model_bytes} bytes"
        )));
    }
    Ok(source.pieces.iter().map(|piece| piece.size).collect())
}

/// The checks of a source that need none of the import's bytes, for the
/// request-body fuzz target (specs/0067, TMF-13).
#[cfg(fuzzing)]
pub fn fuzz_source(source: &PullSource, model_bytes: u64) {
    let settings = ServeSettings {
        allow_pull: true,
        ..ServeSettings::default()
    };
    let _ = check_allowed(source, &settings);
    if let Ok(sizes) = piece_sizes(source, model_bytes)
        && !sizes.is_empty()
    {
        assert_eq!(sizes.iter().sum::<u64>(), model_bytes);
    }
}

/// The digests of the pieces, taken as their bytes arrived, against the
/// source.
pub fn check_pieces(actual: &[Sha256Digest], source: &PullSource) -> Result<(), ServeError> {
    if actual.len() != source.pieces.len() {
        return Err(refused(format!(
            "the source names {} pieces, but {} arrived",
            source.pieces.len(),
            actual.len()
        )));
    }
    for (index, (actual, piece)) in actual.iter().zip(&source.pieces).enumerate() {
        let actual = actual.to_string();
        if actual != piece.sha256 {
            return Err(refused(format!(
                "piece {} of the pulled model has the SHA-256 {actual}, but its source gives {}",
                index + 1,
                piece.sha256
            )));
        }
    }
    Ok(())
}

/// The staged model's SHA-256, header and memory need, against the source
/// and the engine's budget. `parts` are the model's weight files in order
/// with the digests taken as they were staged: one file, or every part of a
/// split model (specs/0154, SPL-9). Answers with the role its header shows
/// (TWI-11, RRK-1), which the model is stored under when the request names
/// none.
pub fn check_staged(
    parts: &[(&Path, Sha256Digest)],
    source: &PullSource,
    projector: Option<&Path>,
    settings: &LoadSettings,
    budget_bytes: u64,
) -> Result<ModelRole, ServeError> {
    let digests = parts.iter().map(|(_, sha256)| *sha256).collect::<Vec<_>>();
    check_digests(&digests, source)?;
    let paths = parts.iter().map(|(path, _)| *path).collect::<Vec<_>>();
    let header = super::model_kind::read_model_header(&paths)?;
    let role = super::model_kind::role_of_header(&header)?;
    let companions = Companions {
        projector_bytes: projector
            .map(|file| super::model_kind::check_projector(&header, file))
            .transpose()?,
    };
    check_fits(
        settings,
        &header,
        companions,
        role.is_pooled(),
        budget_bytes,
    )?;
    Ok(role)
}

/// Refuses a model to be stored that the runtime cannot set up from its
/// header (specs/0192, FAM-11). One that cannot be judged beside the models
/// in use is stored, and its load judges it.
pub fn check_set_up(settings: &LoadSettings, header: &GgufHeader) -> Result<(), ServeError> {
    match settings.check_set_up(header) {
        Ok(()) => Ok(()),
        Err(Unfit::Refused(reason)) => Err(refused(reason)),
        Err(Unfit::NotJudgedNow(reason)) => {
            tracing::info!(reason, "a model is stored before the runtime set it up");
            Ok(())
        }
    }
}

/// Refuses a model to be stored that does not fit. One that cannot be judged
/// beside the models in use is stored, and its load judges it.
pub fn check_fits(
    settings: &LoadSettings,
    header: &GgufHeader,
    companions: Companions,
    pooled: bool,
    budget_bytes: u64,
) -> Result<(), ServeError> {
    match settings.check_fit(header, companions, pooled, budget_bytes) {
        Ok(()) => Ok(()),
        Err(Unfit::Refused(reason)) => Err(refused(reason)),
        Err(Unfit::NotJudgedNow(reason)) => {
            tracing::info!(reason, "a model is stored before it is measured");
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fit::WeightReading;

    fn source(sha256: &str) -> PullSource {
        PullSource {
            url:
                "https://huggingface.co/o/r/resolve/0000000000000000000000000000000000000000/m.gguf"
                    .to_string(),
            sha256: sha256.to_string(),
            digest_source: "publisher".to_string(),
            licence: None,
            parts: Vec::new(),
            drafter: None,
            projector: None,
            pieces: Vec::new(),
        }
    }

    #[test]
    fn pull_is_refused_where_the_site_has_it_off() {
        let mut settings = ServeSettings::default();
        assert!(check_allowed(&source(""), &settings).is_err());
        settings.allow_pull = true;
        assert!(check_allowed(&source(""), &settings).is_ok());
        let mut plain = source("");
        plain.url = "http://example/m.gguf".to_string();
        assert!(check_allowed(&plain, &settings).is_err());
    }

    fn default_settings() -> LoadSettings {
        LoadSettings::of(&ServeSettings::default(), WeightReading::default())
    }

    #[test]
    fn a_file_that_is_not_what_its_source_names_is_refused() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("m.gguf");
        std::fs::write(&path, b"not a model").unwrap();
        let staged = Sha256Digest::of_bytes(b"not a model");
        let error = check_staged(
            &[(path.as_path(), staged)],
            &source(&"0".repeat(64)),
            None,
            &default_settings(),
            u64::MAX,
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("SHA-256"), "{error}");
        let right = staged.to_string();
        let error = check_staged(
            &[(path.as_path(), staged)],
            &source(&right),
            None,
            &default_settings(),
            u64::MAX,
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("GGUF"), "{error}");
    }

    /// SPL-9: every part is checked against its own digest, and a source
    /// naming a different number of parts is refused.
    #[test]
    fn each_pulled_part_is_checked_against_its_own_digest() {
        let directory = tempfile::tempdir().unwrap();
        let first = directory.path().join("a.gguf");
        let second = directory.path().join("b.gguf");
        std::fs::write(&first, b"part one").unwrap();
        std::fs::write(&second, b"part two").unwrap();
        let first_digest = Sha256Digest::of_bytes(b"part one");
        let second_digest = Sha256Digest::of_bytes(b"part two");
        let mut split = source(&first_digest.to_string());
        split.parts.push(PulledPart {
            url: "https://huggingface.co/o/r/resolve/0/m-00002-of-00002.gguf".to_string(),
            sha256: "0".repeat(64),
        });
        let staged = [
            (first.as_path(), first_digest),
            (second.as_path(), second_digest),
        ];
        let error = check_staged(&staged, &split, None, &default_settings(), u64::MAX)
            .unwrap_err()
            .to_string();
        assert!(error.contains("part 2"), "{error}");
        let error = check_staged(&staged[..1], &split, None, &default_settings(), u64::MAX)
            .unwrap_err()
            .to_string();
        assert!(error.contains("names 2 files"), "{error}");
        split.parts[0].sha256 = second_digest.to_string();
        let error = check_staged(&staged, &split, None, &default_settings(), u64::MAX)
            .unwrap_err()
            .to_string();
        assert!(error.contains("GGUF"), "{error}");
    }

    #[test]
    fn a_pulled_part_over_plain_http_is_refused() {
        let settings = ServeSettings {
            allow_pull: true,
            ..ServeSettings::default()
        };
        let mut split = source("");
        split.parts.push(PulledPart {
            url: "http://example/m-00002-of-00002.gguf".to_string(),
            sha256: String::new(),
        });
        assert!(check_allowed(&split, &settings).is_err());
    }
}
