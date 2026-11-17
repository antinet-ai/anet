//! `POST /v1/models/import` (specs/0067, TMF-3 to TMF-8): a language or
//! embedding model, and its projector, arrive over the connection after a
//! JSON description; the service stages them privately, signs the bundle
//! with the site key and imports it. No path a caller names is read.

use super::body::{read_import_description, stage_files};
use super::types::{ImportResponse, ModelImportDescription};
use super::{AppState, import_role, validate_model_name};
use crate::errors::ServeError;
use crate::peer::ConnectionInfo;
use anet_trust::BundleKind;
use anet_trust::PROJECTOR_FILE_NAME;
use anet_trust::sign::{BundleSpec, sign_bundle_directory};
use axum::Json;
use axum::body::Body;
use axum::extract::{ConnectInfo, State};
use axum::http::HeaderMap;
use std::sync::Arc;

/// The header giving the length of the import description at the start of
/// the body.
pub const MODEL_IMPORT_HEADER_BYTES: &str = "x-anet-model-header-bytes";
/// The name the description gives the model file.
pub const MODEL_IMPORT_FILE: &str = "model.gguf";

fn refused(reason: impl Into<String>) -> ServeError {
    ServeError::ModelImportRefused(reason.into())
}

/// The files to stage, in the order their bytes arrive, under the names the
/// bundle uses: `<name>.gguf` for the model and `mmproj.gguf` for a
/// projector (TMF-5).
fn staged_files(
    description: &ModelImportDescription,
    max_total_bytes: u64,
) -> Result<Vec<(String, u64)>, ServeError> {
    let mut model_seen = false;
    let mut projector_seen = false;
    let mut total: u64 = 0;
    let mut staged = Vec::with_capacity(description.files.len());
    for file in &description.files {
        let staged_name = match file.name.as_str() {
            MODEL_IMPORT_FILE if !model_seen => {
                model_seen = true;
                format!("{}.gguf", description.name)
            }
            PROJECTOR_FILE_NAME if !projector_seen => {
                projector_seen = true;
                PROJECTOR_FILE_NAME.to_string()
            }
            MODEL_IMPORT_FILE | PROJECTOR_FILE_NAME => {
                return Err(refused(format!("{:?} is sent twice", file.name)));
            }
            other => {
                return Err(refused(format!(
                    "{other:?} is not a file the import takes; it takes {MODEL_IMPORT_FILE} and {PROJECTOR_FILE_NAME}"
                )));
            }
        };
        if file.size == 0 {
            return Err(refused(format!("{:?} is empty", file.name)));
        }
        total = total
            .checked_add(file.size)
            .ok_or_else(|| refused("the files' sizes overflow"))?;
        staged.push((staged_name, file.size));
    }
    if !model_seen {
        return Err(refused(format!("the import holds no {MODEL_IMPORT_FILE}")));
    }
    if total > max_total_bytes {
        return Err(refused(format!(
            "the files hold {total} bytes; the site allows {max_total_bytes} (model_max_import_bytes)"
        )));
    }
    Ok(staged)
}

/// The description's checks, for the request-body fuzz target
/// (specs/0067, TMF-13).
#[cfg(fuzzing)]
pub(super) fn fuzz_description(body: &[u8], max_total_bytes: u64) {
    if let Ok(description) = serde_json::from_slice::<ModelImportDescription>(body) {
        let _ = validate_model_name(&description.name);
        let _ = import_role(description.role.as_deref());
        let _ = staged_files(&description, max_total_bytes);
    }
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
    // Unsealing the site signing key is the import's authorisation
    // (ImportBundle on Engine), so it runs before any byte of a file is read.
    let signer = state
        .access
        .site_signing_key_pair(&session)
        .map_err(|error| state.settle(&connection, error.into()))?;
    let Ok(_import) = state.model_import.try_lock() else {
        return Err(ServeError::ModelImportBusy.into());
    };
    let settings = state.settings();
    let (description, mut reader): (ModelImportDescription, _) = read_import_description(
        &headers,
        MODEL_IMPORT_HEADER_BYTES,
        body,
        ServeError::ModelImportRefused,
    )
    .await?;
    validate_model_name(&description.name)?;
    let role = import_role(description.role.as_deref())?;
    let files = staged_files(&description, settings.model_max_import_bytes)?;
    let staging = crate::service::private_subdirectory(&state.import_directory)?;
    let outcome = async {
        stage_files(&mut reader, &staging, &files).await?;
        let staged_directory = staging.clone();
        let session_for_import = session.clone();
        let store = Arc::clone(&state.store);
        let spec = BundleSpec {
            role: role.clone(),
            kind: BundleKind::Base,
            version: description.version,
            base_bundle: None,
            entry: format!("{}.gguf", description.name),
        };
        tokio::task::spawn_blocking(move || {
            sign_bundle_directory(&staged_directory, &spec, &signer)?;
            Ok::<_, ServeError>(store.import(&session_for_import, &staged_directory)?)
        })
        .await
        .map_err(|error| ServeError::Engine(format!("the import task failed: {error}")))?
    }
    .await;
    let removed = std::fs::remove_dir_all(&staging).map_err(ServeError::io("remove", &staging));
    let digest = outcome.map_err(|error| state.settle(&connection, error))?;
    removed?;
    Ok(Json(ImportResponse {
        name: description.name,
        version: description.version,
        role: role.to_string(),
        digest: digest.to_string(),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::types::ModelImportFile;

    fn description(files: &[(&str, u64)]) -> ModelImportDescription {
        ModelImportDescription {
            name: "site-model".to_string(),
            version: 1,
            role: None,
            files: files
                .iter()
                .map(|(name, size)| ModelImportFile {
                    name: name.to_string(),
                    size: *size,
                })
                .collect(),
        }
    }

    #[test]
    fn the_model_and_projector_are_staged_under_the_bundle_names() {
        let staged =
            staged_files(&description(&[("model.gguf", 10), ("mmproj.gguf", 5)]), 100).unwrap();
        assert_eq!(
            staged,
            vec![
                ("site-model.gguf".to_string(), 10),
                ("mmproj.gguf".to_string(), 5)
            ]
        );
    }

    #[test]
    fn bad_descriptions_are_refused() {
        let refusal = |files: &[(&str, u64)], limit: u64| {
            staged_files(&description(files), limit)
                .unwrap_err()
                .to_string()
        };
        assert!(refusal(&[("mmproj.gguf", 1)], 100).contains("holds no model.gguf"));
        assert!(refusal(&[("model.gguf", 1), ("model.gguf", 1)], 100).contains("sent twice"));
        assert!(refusal(&[("../model.gguf", 1)], 100).contains("not a file the import takes"));
        assert!(refusal(&[("model.gguf", 0)], 100).contains("is empty"));
        assert!(refusal(&[("model.gguf", 60), ("mmproj.gguf", 41)], 100).contains("allows 100"));
        assert!(refusal(&[("model.gguf", u64::MAX), ("mmproj.gguf", 1)], 100).contains("overflow"));
    }

    #[test]
    fn a_description_with_a_path_is_refused() {
        for text in [
            r#"{"path":"/etc/shadow","name":"m","version":1,"files":[]}"#,
            r#"{"name":"m","version":1,"projector_path":"/x","files":[]}"#,
        ] {
            assert!(
                serde_json::from_str::<ModelImportDescription>(text).is_err(),
                "{text}"
            );
        }
    }
}
