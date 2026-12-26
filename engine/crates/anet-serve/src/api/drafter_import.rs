//! `POST /v1/models/import/drafter` (specs/0174, DRM-22): the drafter that
//! `anet pull` fetched for a model the store holds without one. The service
//! makes the model's next version from its own verified files and the
//! drafter, signs it with the site key, and keeps the version before it.

use super::body::{read_import_description, stage_files};
use super::model_import::{MODEL_IMPORT_HEADER_BYTES, record_pull};
use super::pull_check::{self, PullSource};
use super::types::ImportResponse;
use super::{AppState, model_kind};
use crate::engine::model_name;
use crate::errors::ServeError;
use crate::peer::ConnectionInfo;
use anet_trust::errors::StoreError;
use anet_trust::sign::sign_next_version;
use anet_trust::{
    BundleKind, BundleSummary, DRAFTER_FILE_NAME, FileEntry, ModelRole, ModelStore, Session,
    Sha256Digest, SignerKeyPair,
};
use axum::Json;
use axum::body::Body;
use axum::extract::{ConnectInfo, State};
use axum::http::HeaderMap;
use serde::Deserialize;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// The start of the request's body; the drafter's bytes follow it.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DrafterImportDescription {
    /// The stored bundle that gets the drafter.
    pub bundle: String,
    pub size: u64,
    /// Where the model and the drafter came from.
    pub source: PullSource,
}

fn refused(reason: impl Into<String>) -> ServeError {
    ServeError::ModelImportRefused(reason.into())
}

pub(super) async fn import(
    State(state): State<AppState>,
    ConnectInfo(connection): ConnectInfo<ConnectionInfo>,
    headers: HeaderMap,
    body: Body,
) -> Result<Json<ImportResponse>, super::ApiError> {
    let session = state
        .authenticate(&connection, &headers)
        .map_err(|error| state.settle(&connection, error))?;
    // As for a whole model, unsealing the site signing key is the import's
    // authorisation, so it comes before anything of the drafter is read.
    let signer = state
        .access
        .site_signing_key_pair(&session)
        .map_err(|error| state.settle(&connection, error.into()))?;
    let hold = state.hold_model_import()?;
    let (description, mut reader): (DrafterImportDescription, _) = read_import_description(
        &headers,
        MODEL_IMPORT_HEADER_BYTES,
        body,
        ServeError::ModelImportRefused,
    )
    .await?;
    let held = held_model(&state.store, &session, &description.bundle)?;
    let name = model_name(&held.entry);
    let source = description.source;
    let staging = crate::service::StagingDirectory::create(&state.import_directory)?;
    let outcome = async {
        let settings = state.settings();
        pull_check::check_allowed(&source, &settings)?;
        check_held(&held, &source)?;
        check_size(&held, description.size, settings.model_max_import_bytes)?;
        let files = [(DRAFTER_FILE_NAME.to_string(), description.size)];
        let staged = stage_files(&mut reader, staging.path(), &files).await?;
        let folder = staging.path().to_path_buf();
        let store = Arc::clone(&state.store);
        let (session, source) = (session.clone(), source.clone());
        super::import_blocking(Some(hold), move || {
            check_drafter(&held, &source, &folder, &staged)?;
            import_next_version(&store, &session, &held, &folder, &staged, &signer)
        })
        .await?
    }
    .await;
    let removed = staging.remove();
    record_pull(
        &state,
        &session,
        &source,
        &name,
        outcome.as_ref().map(|(bundle, _)| bundle.to_string()),
    )?;
    let (digest, version) = outcome.map_err(|error| state.settle(&connection, error))?;
    removed?;
    Ok(Json(ImportResponse {
        name,
        version,
        role: ModelRole::EXPLANATION.to_string(),
        digest: digest.to_string(),
    }))
}

fn held_model(
    store: &ModelStore,
    session: &Session,
    bundle: &str,
) -> Result<BundleSummary, ServeError> {
    let digest: Sha256Digest = bundle
        .parse()
        .map_err(|error| refused(format!("the bundle to add the drafter to: {error}")))?;
    store
        .list(session)?
        .into_iter()
        .find(|held| held.digest == digest)
        .ok_or_else(|| StoreError::BundleNotFound(digest).into())
}

fn check_held(held: &BundleSummary, source: &PullSource) -> Result<(), ServeError> {
    if !held.role.is_explanation() || held.kind != BundleKind::Base {
        return Err(refused(format!(
            "a {} bundle takes no drafter; only an explanation model drafts",
            held.role
        )));
    }
    if held.drafter_digest.is_some() {
        return Err(refused("the stored model has a drafter already"));
    }
    pull_check::check_digests(&held.part_digests, source)
}

fn check_size(held: &BundleSummary, size: u64, max_total_bytes: u64) -> Result<(), ServeError> {
    if size == 0 {
        return Err(refused(format!("{DRAFTER_FILE_NAME} is empty")));
    }
    let total = held.bytes.saturating_add(size);
    if total > max_total_bytes {
        return Err(refused(format!(
            "the model with its drafter holds {total} bytes; the site allows {max_total_bytes} (model_max_import_bytes)"
        )));
    }
    Ok(())
}

fn check_drafter(
    held: &BundleSummary,
    source: &PullSource,
    folder: &Path,
    staged: &[FileEntry],
) -> Result<(), ServeError> {
    pull_check::check_pulled_drafter(source, staged)?;
    let parts: Vec<&Path> = held.part_paths.iter().map(PathBuf::as_path).collect();
    let header = model_kind::read_model_header(&parts)?;
    model_kind::check_drafter(&header, &folder.join(DRAFTER_FILE_NAME))
}

/// Signs and imports the model with the drafter in `folder`. The version is
/// above every one of the site's and above the held one, which another
/// signer may have numbered higher: the listing shows the highest.
fn import_next_version(
    store: &ModelStore,
    session: &Session,
    held: &BundleSummary,
    folder: &Path,
    staged: &[FileEntry],
    signer: &SignerKeyPair,
) -> Result<(Sha256Digest, u64), ServeError> {
    let version = store
        .next_version(
            session,
            &held.role,
            BundleKind::Base,
            &signer.public_keys()?.key_ids(),
        )?
        .max(held.version.saturating_add(1));
    let manifest = store.stored_manifest(held.digest)?;
    sign_next_version(folder, &manifest, version, signer, staged)?;
    let digest = store.import_next_version(session, folder, held.digest)?;
    Ok((digest, version))
}

/// The description's reading, for the request-body fuzz target (specs/0067,
/// TMF-13).
#[cfg(fuzzing)]
pub(super) fn fuzz_description(body: &[u8]) {
    if let Ok(description) = serde_json::from_slice::<DrafterImportDescription>(body) {
        let _ = description.bundle.parse::<Sha256Digest>();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::pull_check::PulledPart;

    fn held() -> BundleSummary {
        BundleSummary {
            digest: Sha256Digest::of_bytes(b"bundle"),
            role: ModelRole::explanation(),
            kind: BundleKind::Base,
            version: 3,
            signer: "site".to_string(),
            entry: "m.gguf".to_string(),
            entry_path: PathBuf::from("m.gguf"),
            projector_path: None,
            drafter_digest: None,
            part_paths: vec![PathBuf::from("m.gguf")],
            part_digests: vec![Sha256Digest::of_bytes(b"model")],
            bytes: 100,
        }
    }

    fn source() -> PullSource {
        PullSource {
            url: "https://hub.example/o/r/resolve/1/m.gguf".to_string(),
            sha256: Sha256Digest::of_bytes(b"model").to_string(),
            digest_source: "signed-catalog".to_string(),
            licence: None,
            parts: Vec::new(),
            drafter: Some(PulledPart {
                url: "https://hub.example/o/s/resolve/1/s.gguf".to_string(),
                sha256: Sha256Digest::of_bytes(b"drafter").to_string(),
            }),
        }
    }

    #[test]
    fn only_a_chat_model_with_the_named_files_and_no_drafter_gets_one() {
        assert!(check_held(&held(), &source()).is_ok());
        let refusal = |change: fn(&mut BundleSummary)| {
            let mut held = held();
            change(&mut held);
            check_held(&held, &source()).unwrap_err().to_string()
        };
        assert!(refusal(|held| held.role = ModelRole::embedding()).contains("takes no drafter"));
        assert!(refusal(|held| held.kind = BundleKind::Adapter).contains("takes no drafter"));
        assert!(
            refusal(|held| held.drafter_digest = Some(Sha256Digest::of_bytes(b"other")))
                .contains("already")
        );
        assert!(
            refusal(|held| held.part_digests = vec![Sha256Digest::of_bytes(b"other")])
                .contains("SHA-256")
        );
    }

    #[test]
    fn the_site_s_limit_counts_the_model_with_its_drafter() {
        assert!(check_size(&held(), 20, 120).is_ok());
        let refused = check_size(&held(), 21, 120).unwrap_err().to_string();
        assert!(refused.contains("121 bytes"), "{refused}");
        assert!(check_size(&held(), 0, 120).is_err());
    }

    #[test]
    fn a_description_names_no_path() {
        let source =
            r#"{"url":"https://h/m","sha256":"","digest_source":"publisher","licence":null}"#;
        let described = |further: &str| {
            let text = format!(r#"{{"bundle":"","size":1,"source":{source}{further}}}"#);
            serde_json::from_str::<DrafterImportDescription>(&text)
        };
        assert!(described("").is_ok());
        assert!(described(r#","path":"/etc/shadow""#).is_err());
    }
}
