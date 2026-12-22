//! `PUT` and `DELETE /v1/models/{name}/limits` (specs/0171, CDA-14): the
//! context, output, messages and tools of one model, apart from the rest of
//! the site's settings, so a caller that changes them undoes nobody's
//! other change.

use super::{ApiError, AppState, parse_body};
use crate::errors::ServeError;
use crate::peer::ConnectionInfo;
use anet_trust::{Action, ModelLimits, Session};
use axum::Json;
use axum::extract::{ConnectInfo, Path, State};
use axum::http::HeaderMap;
use bytes::Bytes;
use serde::Serialize;

#[derive(Debug, Serialize)]
pub(super) struct ChangedLimits {
    model: String,
    /// What the model has of its own now; `null` when it has the site's.
    limits: Option<ModelLimits>,
    /// What it had before, for a caller that has to put it back.
    earlier: Option<ModelLimits>,
}

pub(super) async fn set(
    State(state): State<AppState>,
    ConnectInfo(connection): ConnectInfo<ConnectionInfo>,
    Path(name): Path<String>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Json<ChangedLimits>, ApiError> {
    let session = state.authorized_session(&connection, &headers, Action::ChangeSettings)?;
    let limits: ModelLimits = parse_body(&body, &state.settings())?;
    let listed = state
        .engine
        .models(&session)
        .map_err(|error| state.settle(&connection, error))?;
    if !listed.iter().any(|model| model.name == name) {
        return Err(ServeError::UnknownModel(name).into());
    }
    change(&state, &connection, &session, name, Some(limits))
}

pub(super) async fn reset(
    State(state): State<AppState>,
    ConnectInfo(connection): ConnectInfo<ConnectionInfo>,
    Path(name): Path<String>,
    headers: HeaderMap,
) -> Result<Json<ChangedLimits>, ApiError> {
    let session = state.authenticate(&connection, &headers)?;
    change(&state, &connection, &session, name, None)
}

fn change(
    state: &AppState,
    connection: &ConnectionInfo,
    session: &Session,
    model: String,
    limits: Option<ModelLimits>,
) -> Result<Json<ChangedLimits>, ApiError> {
    let earlier = state
        .access
        .set_model_limits(session, &model, limits)
        .map_err(|error| state.settle(connection, error.into()))?;
    Ok(Json(ChangedLimits {
        model,
        limits,
        earlier,
    }))
}
