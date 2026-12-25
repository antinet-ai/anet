//! `GET /v1/changes` and what is asked of one of them (specs/0177, CHG-14 to CHG-19, CHG-25): the
//! changes that a caller's own answers prepared are listed, shown whole, and made, declined or
//! taken back on that person's word, which names the change as it was shown.

use super::{ApiError, AppState, parse_body};
use crate::connections::Connections;
use crate::errors::ServeError;
use crate::peer::{ConnectionInfo, Entry};
use crate::site_changes::{ShownChange, SiteChanges, state_name};
use anet_changes::{ChangeState, ChangeSummary, Direction};
use anet_trust::{Session, Sha256Digest, SiteProfile};
use axum::Json;
use axum::extract::{ConnectInfo, Path, State};
use axum::http::HeaderMap;
use bytes::Bytes;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Decision {
    /// The digest under which the change was shown.
    digest: Sha256Digest,
}

#[derive(Debug, Serialize)]
pub(super) struct ListedChange {
    number: u64,
    connection: String,
    prepared_at: DateTime<Utc>,
    state: &'static str,
    /// When it was made, declined or ended.
    #[serde(skip_serializing_if = "Option::is_none")]
    since: Option<DateTime<Utc>>,
    /// How many files it touches.
    count: usize,
}

impl From<ChangeSummary> for ListedChange {
    fn from(summary: ChangeSummary) -> Self {
        Self {
            state: state_name(&summary.state),
            since: match &summary.state {
                ChangeState::Waiting | ChangeState::BeingMade => None,
                ChangeState::Made { at }
                | ChangeState::BeingTakenBack { made_at: at }
                | ChangeState::Mixed { at, .. }
                | ChangeState::Ended { at, .. } => Some(*at),
            },
            number: summary.number,
            connection: summary.connection,
            prepared_at: summary.prepared_at,
            count: summary.count,
        }
    }
}

#[derive(Debug, Serialize)]
pub(super) struct ListedChanges {
    data: Vec<ListedChange>,
    /// Stored changes that do not open, for who manages the connections.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    damaged: Vec<u64>,
}

/// A change with all its contents, as text that is safe to print.
#[derive(Debug, Serialize)]
pub(super) struct WholeChange {
    #[serde(flatten)]
    change: ListedChange,
    digest: Sha256Digest,
    text: String,
}

impl From<ShownChange> for WholeChange {
    fn from(shown: ShownChange) -> Self {
        Self {
            digest: shown.summary.digest,
            change: shown.summary.into(),
            text: shown.text,
        }
    }
}

async fn on_changes<T: Send + 'static>(
    state: &AppState,
    connection: &ConnectionInfo,
    headers: &HeaderMap,
    work: impl FnOnce(&SiteChanges, &Session) -> Result<T, ServeError> + Send + 'static,
) -> Result<T, ApiError> {
    let is_personal = state.access.settings().profile == SiteProfile::Personal;
    let may_come_from_there = match connection.entry {
        Entry::OwnSocket => true,
        Entry::Network => !is_personal,
        Entry::LocalPort | Entry::EditorPort => false,
    };
    if !may_come_from_there {
        return Err(ServeError::ChangesOverPort.into());
    }
    let session = state.authenticate(connection, headers)?;
    let connections: Arc<Connections> = state
        .connections
        .as_ref()
        .map(Arc::clone)
        .ok_or(ServeError::ConnectionsNotConfigured)?;
    tokio::task::spawn_blocking(move || work(connections.changes(), &session))
        .await
        .map_err(|error| ServeError::Engine(format!("the change task failed: {error}")))?
        .map_err(|error| state.settle(connection, error).into())
}

pub(super) async fn list(
    State(state): State<AppState>,
    ConnectInfo(connection): ConnectInfo<ConnectionInfo>,
    headers: HeaderMap,
) -> Result<Json<ListedChanges>, ApiError> {
    let listed = on_changes(&state, &connection, &headers, SiteChanges::list).await?;
    Ok(Json(ListedChanges {
        data: listed.changes.into_iter().map(ListedChange::from).collect(),
        damaged: listed.damaged,
    }))
}

pub(super) async fn show(
    State(state): State<AppState>,
    ConnectInfo(connection): ConnectInfo<ConnectionInfo>,
    Path(number): Path<u64>,
    headers: HeaderMap,
) -> Result<Json<WholeChange>, ApiError> {
    show_as(&state, &connection, &headers, number, Direction::Make).await
}

pub(super) async fn show_undo(
    State(state): State<AppState>,
    ConnectInfo(connection): ConnectInfo<ConnectionInfo>,
    Path(number): Path<u64>,
    headers: HeaderMap,
) -> Result<Json<WholeChange>, ApiError> {
    show_as(&state, &connection, &headers, number, Direction::TakeBack).await
}

async fn show_as(
    state: &AppState,
    connection: &ConnectionInfo,
    headers: &HeaderMap,
    number: u64,
    direction: Direction,
) -> Result<Json<WholeChange>, ApiError> {
    let shown = on_changes(state, connection, headers, move |changes, session| {
        changes.show(session, number, direction)
    })
    .await?;
    Ok(Json(shown.into()))
}

type Decide = fn(&SiteChanges, &Session, u64, Sha256Digest) -> Result<ChangeSummary, ServeError>;

async fn decide(
    state: &AppState,
    connection: &ConnectionInfo,
    headers: &HeaderMap,
    number: u64,
    body: &Bytes,
    decision: Decide,
) -> Result<Json<ListedChange>, ApiError> {
    let Decision { digest } = parse_body(body, &state.settings())?;
    let decided = on_changes(state, connection, headers, move |changes, session| {
        decision(changes, session, number, digest)
    })
    .await?;
    Ok(Json(decided.into()))
}

pub(super) async fn approve(
    State(state): State<AppState>,
    ConnectInfo(connection): ConnectInfo<ConnectionInfo>,
    Path(number): Path<u64>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Json<ListedChange>, ApiError> {
    decide(
        &state,
        &connection,
        &headers,
        number,
        &body,
        SiteChanges::make,
    )
    .await
}

pub(super) async fn decline(
    State(state): State<AppState>,
    ConnectInfo(connection): ConnectInfo<ConnectionInfo>,
    Path(number): Path<u64>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Json<ListedChange>, ApiError> {
    decide(
        &state,
        &connection,
        &headers,
        number,
        &body,
        SiteChanges::decline,
    )
    .await
}

pub(super) async fn undo(
    State(state): State<AppState>,
    ConnectInfo(connection): ConnectInfo<ConnectionInfo>,
    Path(number): Path<u64>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Json<ListedChange>, ApiError> {
    decide(
        &state,
        &connection,
        &headers,
        number,
        &body,
        SiteChanges::take_back,
    )
    .await
}
