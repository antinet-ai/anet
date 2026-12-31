//! `DELETE /v1/models/{name}` (specs/0156, CMD-7): a model is removed by
//! the name it is served under, with every stored version of it. The local
//! API's `DELETE /api/delete` comes here too.

use super::bundles::bundles_in_use;
use super::types::{RemovedModel, RemovedVersion};
use super::{ApiError, AppState, import_blocking, store_model_name};
use crate::engine::{UnloadReason, model_name};
use crate::errors::ServeError;
use crate::peer::ConnectionInfo;
use anet_trust::errors::StoreError;
use anet_trust::{Action, BundleSummary, Resource, Session};
use axum::Json;
use axum::extract::{ConnectInfo, Path, State};
use axum::http::HeaderMap;

pub(super) async fn remove(
    State(state): State<AppState>,
    ConnectInfo(connection): ConnectInfo<ConnectionInfo>,
    Path(name): Path<String>,
    headers: HeaderMap,
) -> Result<Json<RemovedModel>, ApiError> {
    Ok(Json(
        remove_model(&state, &connection, &headers, name).await?,
    ))
}

/// Removes the model `name` for a caller permitted `ImportBundle`, the
/// permission the imports check. The model-import lock is held throughout,
/// so no import adds a version while its others are removed.
pub(super) async fn remove_model(
    state: &AppState,
    connection: &ConnectionInfo,
    headers: &HeaderMap,
    name: String,
) -> Result<RemovedModel, ServeError> {
    let name = store_model_name(&name);
    let session = state.authorized_session(connection, headers, Action::ImportBundle)?;
    let import_hold = state.hold_model_import()?;
    let state_for_removal = state.clone();
    import_blocking(Some(import_hold), move || {
        remove_every_version(&state_for_removal, &session, name)
    })
    .await?
    .map_err(|error| state.settle(connection, error))
}

fn remove_every_version(
    state: &AppState,
    session: &Session,
    name: String,
) -> Result<RemovedModel, ServeError> {
    let mut versions: Vec<BundleSummary> = state
        .store
        .list(session)?
        .into_iter()
        .filter(|bundle| is_listed_model(bundle) && model_name(&bundle.entry) == name)
        .collect();
    if versions.is_empty() {
        return Err(ServeError::UnknownModel(name));
    }
    unload_if_idle(state, session, &name)?;
    let _no_load_starts = state.engine.hold_loads();
    let in_use = bundles_in_use(state, session)?;
    if let Some(loaded) = versions
        .iter()
        .find(|bundle| in_use.contains(&bundle.digest))
    {
        return Err(StoreError::BundleLoaded(loaded.digest).into());
    }
    // The highest version goes last: when a removal fails part way, what is
    // served under the name is still what was served before.
    versions.sort_by_key(|bundle| bundle.version);
    let mut removed = Vec::with_capacity(versions.len());
    for bundle in versions {
        state.store.remove(session, bundle.digest, &in_use)?;
        removed.push(RemovedVersion {
            version: bundle.version,
            digest: bundle.digest.to_string(),
        });
    }
    state.access.forget_removed_model_limits(session, &name)?;
    Ok(RemovedModel {
        model: name,
        removed,
    })
}

/// The bundles `GET /v1/models` lists: every other kind has routes and
/// names of its own.
fn is_listed_model(bundle: &BundleSummary) -> bool {
    bundle.role.is_language_model() || bundle.role.is_micro_chat() || bundle.role.is_transcription()
}

fn unload_if_idle(state: &AppState, session: &Session, name: &str) -> Result<(), ServeError> {
    let Some(loaded) = state
        .engine
        .loaded()
        .into_iter()
        .find(|model| model.name == name)
    else {
        return Ok(());
    };
    state
        .access
        .authorize(session, Action::UnloadModel, Resource::Engine)?;
    if loaded.in_flight > 0 {
        return Err(ServeError::ModelAnswering(name.to_string()));
    }
    state
        .engine
        .unload(Some(session), name, UnloadReason::Requested)?;
    Ok(())
}
