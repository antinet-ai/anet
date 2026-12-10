//! `POST /v1/bundles` (specs/0086, PSM-1 to PSM-5): a signed bundle that is
//! not a vision bundle, such as a decision model or an inference runtime,
//! arrives over the connection as its envelope and files and goes into the
//! model store after the store's own signature, role and digest checks.
//! `DELETE /v1/bundles/{digest}` (specs/0144, LCF-4) removes a stored bundle
//! that nothing has loaded.

use super::body::IMPORT_PIECE_WAIT;
use super::signed_bundle::{
    BundleChecks, BundleRead, ImportedBundle, RefusedBundle, import_signed_bundle, record_refusal,
};
use super::{ApiError, AppState};
use crate::errors::ServeError;
use crate::peer::ConnectionInfo;
use anet_trust::vision::VisionRole;
use anet_trust::{Action, CheckedManifest, SecurityEventKind, Session, Sha256Digest};
use axum::Json;
use axum::body::Body;
use axum::extract::{ConnectInfo, Path, State};
use axum::http::HeaderMap;
use serde::Serialize;
use std::collections::BTreeSet;

/// The general route's one check of its own: vision bundles go through the
/// vision route, which checks the chip and the config (PSM-4).
struct GeneralBundle;

impl BundleChecks for GeneralBundle {
    fn check_manifest(&self, checked: &CheckedManifest) -> Result<(), ServeError> {
        if VisionRole::of(&checked.manifest.role).is_some() {
            return Err(ServeError::BundleRefused(format!(
                "{} is a vision role; import vision bundles with `anet vision import`",
                checked.manifest.role
            )));
        }
        Ok(())
    }
}

pub(super) async fn import(
    State(state): State<AppState>,
    ConnectInfo(connection): ConnectInfo<ConnectionInfo>,
    headers: HeaderMap,
    body: Body,
) -> Result<Json<ImportedBundle>, ApiError> {
    let session = state.authorized_session(&connection, &headers, Action::ImportBundle)?;
    // One model import at a time, whichever route it came by (PSM-5).
    let import_hold = match state.hold_model_import() {
        Ok(import_hold) => import_hold,
        Err(busy) => {
            let principal = state.access.pseudonym(session.principal())?;
            record_refusal(
                &state,
                SecurityEventKind::BundleImportRefused,
                &principal,
                &busy,
                &RefusedBundle::default(),
            )?;
            return Err(busy.into());
        }
    };
    let settings = state.settings();
    let read = BundleRead {
        refused: ServeError::BundleRefused,
        too_large: |limit| ServeError::BundleTooLarge { limit },
        max_bytes: settings.model_max_import_bytes,
        wait: IMPORT_PIECE_WAIT,
        checks: &GeneralBundle,
        refusal_event: SecurityEventKind::BundleImportRefused,
    };
    let imported = import_signed_bundle(
        &state,
        &connection,
        &session,
        &headers,
        body,
        read,
        Some(import_hold),
    )
    .await?;
    Ok(Json(imported))
}

#[derive(Debug, Serialize)]
pub struct RemovedBundle {
    pub digest: String,
    pub removed: bool,
}

/// Every bundle something in the service has in use: the engine's and the
/// speech models that are loaded, the typed models and the runtime their
/// runners load, the tasks' models and runtimes, and the vision tier's
/// active set. A typed model's runtime is not told apart, so every typed
/// runtime bundle counts as in use while any typed model is loaded.
fn bundles_in_use(
    state: &AppState,
    session: &Session,
) -> Result<BTreeSet<Sha256Digest>, ServeError> {
    let mut in_use: BTreeSet<Sha256Digest> = state
        .engine
        .models(session)?
        .into_iter()
        .chain(state.transcriptions.models(session)?)
        .filter(|model| model.loaded)
        .map(|model| model.digest)
        .collect();
    let typed_loaded: Vec<Sha256Digest> = state
        .typed
        .list(session)?
        .into_iter()
        .filter(|model| model.loaded)
        .map(|model| model.digest)
        .collect();
    if !typed_loaded.is_empty() {
        in_use.extend(typed_loaded);
        in_use.extend(
            state
                .store
                .list(session)?
                .into_iter()
                .filter(|bundle| bundle.role.is_typed_decision_runtime())
                .map(|bundle| bundle.digest),
        );
    }
    in_use.extend(state.tasks.loaded_bundles());
    in_use.extend(state.settings().vision_models);
    Ok(in_use)
}

/// Removes a stored bundle, for a caller permitted `ImportBundle`, the
/// permission the imports check; a bundle in use is refused (LCF-4). It
/// holds the model-import lock, so no import runs beside it.
pub(super) async fn remove(
    State(state): State<AppState>,
    ConnectInfo(connection): ConnectInfo<ConnectionInfo>,
    Path(digest): Path<String>,
    headers: HeaderMap,
) -> Result<Json<RemovedBundle>, ApiError> {
    let session = state.authorized_session(&connection, &headers, Action::ImportBundle)?;
    let bundle: Sha256Digest = digest.parse().map_err(|error| ServeError::Bound {
        field: "digest",
        reason: format!("is not a SHA-256 digest: {error}"),
    })?;
    let import_hold = state.hold_model_import()?;
    let state_for_removal = state.clone();
    super::import_blocking(Some(import_hold), move || {
        let in_use = bundles_in_use(&state_for_removal, &session)?;
        state_for_removal.store.remove(&session, bundle, &in_use)?;
        Ok::<_, ServeError>(())
    })
    .await?
    .map_err(|error| state.settle(&connection, error))?;
    Ok(Json(RemovedBundle {
        digest: bundle.to_string(),
        removed: true,
    }))
}
