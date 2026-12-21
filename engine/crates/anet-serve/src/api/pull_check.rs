//! The service's own check of a model the `anet pull` command downloaded
//! (specs/0147, TWI-4, TWI-6, TWI-15): the command checked it before it
//! sent it, and the service checks it again on the bytes it staged, so a
//! command that was changed or skipped its check cannot put a wrong file
//! in the store. The service's digest is taken as the bytes arrive, so the
//! check reads nothing again (TWI-5). The service itself never downloads anything.

use crate::errors::ServeError;
use anet_explain::memory::LoadEstimate;
use anet_trust::{ModelRole, ServeSettings, Sha256Digest};
use serde::Deserialize;
use std::num::NonZeroU32;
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
}

/// One further part of a pulled split model.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PulledPart {
    pub url: String,
    pub sha256: String,
}

fn refused(reason: impl Into<String>) -> ServeError {
    ServeError::ModelImportRefused(reason.into())
}

pub fn check_allowed(source: &PullSource, settings: &ServeSettings) -> Result<(), ServeError> {
    match source.digest_source.as_str() {
        // A copy from another engine's store on this machine leaves nothing
        // to switch on: no connection was made (TWI-11).
        "local-copy" if source.url.starts_with("local:") => Ok(()),
        "local-copy" => Err(refused("a local copy's url starts with local:")),
        "signed-catalog" | "publisher" if !settings.allow_pull => Err(refused(
            "pulling models is off on this site; a ConfigureAdmin turns it on with serve.allow_pull",
        )),
        "signed-catalog" | "publisher"
            if !source.url.starts_with("https://")
                || source
                    .parts
                    .iter()
                    .any(|part| !part.url.starts_with("https://")) =>
        {
            Err(refused("a pulled model's url is an HTTPS address"))
        }
        "signed-catalog" | "publisher" => Ok(()),
        _ => Err(refused(
            "digest_source is signed-catalog, publisher or local-copy",
        )),
    }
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
    settings: &ServeSettings,
    budget_bytes: u64,
) -> Result<ModelRole, ServeError> {
    let expected = std::iter::once(source.sha256.as_str())
        .chain(source.parts.iter().map(|part| part.sha256.as_str()))
        .collect::<Vec<_>>();
    if expected.len() != parts.len() {
        return Err(refused(format!(
            "the pulled model's source names {} files, but {} were sent",
            expected.len(),
            parts.len()
        )));
    }
    for (index, ((_, staged_sha256), expected)) in parts.iter().zip(&expected).enumerate() {
        let actual = staged_sha256.to_string();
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
    let paths = parts.iter().map(|(path, _)| *path).collect::<Vec<_>>();
    let header = super::model_kind::read_model_header(&paths)?;
    let role = super::model_kind::role_of_header(&header)?;
    drop(header);
    let repack = matches!(settings.device, anet_trust::ServeDevice::Cpu) && settings.repack;
    let sequences = NonZeroU32::new(settings.sequences_per_model).unwrap_or(NonZeroU32::MIN);
    let estimate = LoadEstimate::for_files(&paths, repack, settings.context_tokens, sequences)
        .map_err(|error| {
            refused(format!(
                "the pulled model's memory cannot be estimated: {error}"
            ))
        })?;
    let needed = estimate.kept_reservation(anet_trust::MODEL_FILES_ARE_SEALED_COPIES);
    if needed > budget_bytes {
        return Err(refused(format!(
            "the model needs {} MiB at a {}-token context, and the engine's memory budget is {} MiB",
            needed >> 20,
            settings.context_tokens,
            budget_bytes >> 20
        )));
    }
    Ok(role)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn source(sha256: &str) -> PullSource {
        PullSource {
            url:
                "https://huggingface.co/o/r/resolve/0000000000000000000000000000000000000000/m.gguf"
                    .to_string(),
            sha256: sha256.to_string(),
            digest_source: "publisher".to_string(),
            licence: None,
            parts: Vec::new(),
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

    #[test]
    fn a_file_that_is_not_what_its_source_names_is_refused() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("m.gguf");
        std::fs::write(&path, b"not a model").unwrap();
        let staged = Sha256Digest::of_bytes(b"not a model");
        let error = check_staged(
            &[(path.as_path(), staged)],
            &source(&"0".repeat(64)),
            &ServeSettings::default(),
            u64::MAX,
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("SHA-256"), "{error}");
        let right = staged.to_string();
        let error = check_staged(
            &[(path.as_path(), staged)],
            &source(&right),
            &ServeSettings::default(),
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
        let error = check_staged(&staged, &split, &ServeSettings::default(), u64::MAX)
            .unwrap_err()
            .to_string();
        assert!(error.contains("part 2"), "{error}");
        let error = check_staged(&staged[..1], &split, &ServeSettings::default(), u64::MAX)
            .unwrap_err()
            .to_string();
        assert!(error.contains("names 2 files"), "{error}");
        split.parts[0].sha256 = second_digest.to_string();
        let error = check_staged(&staged, &split, &ServeSettings::default(), u64::MAX)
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
