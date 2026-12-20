//! The service's own check of a model the `anet pull` command downloaded
//! (specs/0147, TWI-4, TWI-6, TWI-15): the command checked it before it
//! sent it, and the service checks it again on the bytes it staged, so a
//! command that was changed or skipped its check cannot put a wrong file
//! in the store. The service itself never downloads anything.

use crate::errors::ServeError;
use anet_explain::memory::LoadEstimate;
use anet_trust::{ModelRole, ServeSettings};
use serde::Deserialize;
use std::io::Read;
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
        "signed-catalog" | "publisher" if !source.url.starts_with("https://") => {
            Err(refused("a pulled model's url is an HTTPS address"))
        }
        "signed-catalog" | "publisher" => Ok(()),
        _ => Err(refused(
            "digest_source is signed-catalog, publisher or local-copy",
        )),
    }
}

/// The staged model's SHA-256, header and memory need, against the source
/// and the engine's budget. Answers with the role the model is stored under
/// when the request names none: an embedding model's header gives a pooling
/// type, which no chat model's does, so a copied or pulled embedding model
/// is not stored as a chat model (TWI-11).
pub fn check_staged(
    model: &Path,
    source: &PullSource,
    settings: &ServeSettings,
    budget_bytes: u64,
) -> Result<ModelRole, ServeError> {
    let actual = sha256_of(model)?;
    if actual != source.sha256 {
        return Err(refused(format!(
            "the pulled model's SHA-256 is {actual}, but its source gives {}",
            source.sha256
        )));
    }
    let header = anet_gguf::read(model).map_err(|error| {
        refused(format!(
            "the pulled model is not a GGUF model anet can read: {error}"
        ))
    })?;
    let architecture = header
        .string("general.architecture")
        .map_err(|error| refused(format!("the pulled model's header: {error}")))?
        .ok_or_else(|| refused("the pulled model's header names no general.architecture"))?;
    let role = if header.get(&format!("{architecture}.pooling_type")).is_some() {
        ModelRole::embedding()
    } else {
        ModelRole::explanation()
    };
    let repack = matches!(settings.device, anet_trust::ServeDevice::Cpu) && settings.repack;
    let sequences = NonZeroU32::new(settings.sequences_per_model).unwrap_or(NonZeroU32::MIN);
    let estimate = LoadEstimate::for_file(model, repack, settings.context_tokens, sequences)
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

fn sha256_of(path: &Path) -> Result<String, ServeError> {
    let mut file = std::fs::File::open(path).map_err(ServeError::io("open", path))?;
    let mut context = aws_lc_rs::digest::Context::new(&aws_lc_rs::digest::SHA256);
    let mut buffer = vec![0u8; 1 << 20];
    loop {
        let read = file
            .read(&mut buffer)
            .map_err(ServeError::io("read", path))?;
        if read == 0 {
            break;
        }
        context.update(&buffer[..read]);
    }
    Ok(context
        .finish()
        .as_ref()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect())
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
        let error = check_staged(
            &path,
            &source(&"0".repeat(64)),
            &ServeSettings::default(),
            u64::MAX,
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("SHA-256"), "{error}");
        let right = sha256_of(&path).unwrap();
        let error = check_staged(&path, &source(&right), &ServeSettings::default(), u64::MAX)
            .unwrap_err()
            .to_string();
        assert!(error.contains("GGUF"), "{error}");
    }
}
