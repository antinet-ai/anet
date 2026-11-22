//! `POST /v1/bundles` (specs/0086, PSM-1 to PSM-5): a signed bundle that is
//! not a vision bundle, such as a decision model or an inference runtime,
//! arrives over the connection as its envelope and files and goes into the
//! model store after the store's own signature, role and digest checks.

use super::body::IMPORT_PIECE_WAIT;
use super::signed_bundle::{
    BundleChecks, BundleRead, ImportedBundle, RefusedBundle, import_signed_bundle, record_refusal,
};
use super::{ApiError, AppState};
use crate::errors::ServeError;
use crate::peer::ConnectionInfo;
use anet_trust::vision::VisionRole;
use anet_trust::{Action, CheckedManifest, SecurityEventKind};
use axum::Json;
use axum::body::Body;
use axum::extract::{ConnectInfo, State};
use axum::http::HeaderMap;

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
    let Ok(_import) = state.model_import.try_lock() else {
        let principal = state.access.pseudonym(session.principal())?;
        record_refusal(
            &state,
            SecurityEventKind::BundleImportRefused,
            &principal,
            &ServeError::ModelImportBusy,
            &RefusedBundle::default(),
        )?;
        return Err(ServeError::ModelImportBusy.into());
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
    let imported =
        import_signed_bundle(&state, &connection, &session, &headers, body, read).await?;
    Ok(Json(imported))
}
