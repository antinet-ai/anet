//! `GET /v1/connections`, and `PUT` and `DELETE /v1/connections/{name}` (specs/0170, CNX-1):
//! the folders and databases the site's models answer from. A connection names a path of this
//! machine, so it is managed over the site's own socket only.

use super::{ApiError, AppState, parse_body};
use crate::connections::{Connections, DescribedConnection};
use crate::errors::ServeError;
use crate::peer::ConnectionInfo;
use anet_connections::Contents;
use anet_trust::{ConnectionSource, ConnectionUsers, PeerAccount, Session};
use axum::Json;
use axum::extract::{ConnectInfo, Path, State};
use axum::http::HeaderMap;
use bytes::Bytes;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::path::PathBuf;
use std::sync::Arc;

/// `"everyone"`, or a list of names.
#[derive(Debug, Serialize, Deserialize)]
#[serde(untagged)]
enum Users {
    All(Everyone),
    Named(BTreeSet<String>),
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Everyone {
    Everyone,
}

impl From<Users> for ConnectionUsers {
    fn from(users: Users) -> Self {
        match users {
            Users::All(Everyone::Everyone) => Self::Everyone,
            Users::Named(names) => Self::Named(names),
        }
    }
}

impl From<ConnectionUsers> for Users {
    fn from(users: ConnectionUsers) -> Self {
        match users {
            ConnectionUsers::Everyone => Self::All(Everyone::Everyone),
            ConnectionUsers::Named(names) => Self::Named(names),
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct WantedConnection {
    path: PathBuf,
    /// Left out, a new connection is the caller's alone and an earlier one
    /// keeps its users.
    #[serde(default)]
    users: Option<Users>,
}

#[derive(Debug, Serialize)]
pub(super) struct ShownConnection {
    name: String,
    kind: &'static str,
    path: PathBuf,
    users: Users,
    tools: Vec<ShownTool>,
    /// Why it cannot be used now.
    #[serde(skip_serializing_if = "Option::is_none")]
    problem: Option<String>,
    /// A new folder's files, counted once when it is connected.
    #[serde(skip_serializing_if = "Option::is_none")]
    files: Option<CountedFiles>,
}

#[derive(Debug, Serialize)]
struct ShownTool {
    name: &'static str,
    description: String,
}

#[derive(Debug, Serialize)]
struct CountedFiles {
    text: usize,
    other: usize,
    all_counted: bool,
}

#[derive(Debug, Serialize)]
pub(super) struct ShownConnections {
    data: Vec<ShownConnection>,
}

#[derive(Debug, Serialize)]
pub(super) struct RemovedConnection {
    name: String,
    removed: bool,
}

impl From<DescribedConnection> for ShownConnection {
    fn from(described: DescribedConnection) -> Self {
        let kind = described.connection.source.kind();
        let (ConnectionSource::Folder { path } | ConnectionSource::Database { path }) =
            described.connection.source;
        Self {
            name: described.name,
            kind,
            path,
            users: described.connection.users.into(),
            tools: described
                .tools
                .into_iter()
                .map(|tool| ShownTool {
                    name: tool.name,
                    description: tool.description,
                })
                .collect(),
            problem: described.problem.map(|problem| problem.to_string()),
            files: None,
        }
    }
}

/// Runs `work` on the site's connections off the async threads, since it
/// reads files.
async fn on_connections<T: Send + 'static>(
    state: &AppState,
    connection: &ConnectionInfo,
    headers: &HeaderMap,
    work: impl FnOnce(&Connections, &Session) -> Result<T, ServeError> + Send + 'static,
) -> Result<T, ApiError> {
    let over_own_socket = matches!(
        connection.peer.account,
        PeerAccount::Unix { .. } | PeerAccount::Windows { .. }
    ) && !connection.loopback;
    if !over_own_socket {
        return Err(ServeError::ConnectionsOverNetwork.into());
    }
    let session = state.authenticate(connection, headers)?;
    let connections = state
        .connections
        .as_ref()
        .map(Arc::clone)
        .ok_or(ServeError::ConnectionsNotConfigured)?;
    tokio::task::spawn_blocking(move || work(&connections, &session))
        .await
        .map_err(|error| ServeError::Engine(format!("the connection task failed: {error}")))?
        .map_err(|error| state.settle(connection, error).into())
}

pub(super) async fn list(
    State(state): State<AppState>,
    ConnectInfo(connection): ConnectInfo<ConnectionInfo>,
    headers: HeaderMap,
) -> Result<Json<ShownConnections>, ApiError> {
    let described = on_connections(&state, &connection, &headers, |connections, session| {
        connections.list(session)
    })
    .await?;
    Ok(Json(ShownConnections {
        data: described.into_iter().map(ShownConnection::from).collect(),
    }))
}

pub(super) async fn set(
    State(state): State<AppState>,
    ConnectInfo(connection): ConnectInfo<ConnectionInfo>,
    Path(name): Path<String>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Json<ShownConnection>, ApiError> {
    let wanted: WantedConnection = parse_body(&body, &state.settings())?;
    let (described, contents) = on_connections(
        &state,
        &connection,
        &headers,
        move |connections, session| {
            let users = wanted.users.map(ConnectionUsers::from);
            connections.set(session, &name, &wanted.path, users)
        },
    )
    .await?;
    let files = match contents {
        Contents::Folder(folder) => Some(CountedFiles {
            text: folder.text_files,
            other: folder.other_files,
            all_counted: folder.is_whole,
        }),
        Contents::Database => None,
    };
    Ok(Json(ShownConnection {
        files,
        ..described.into()
    }))
}

pub(super) async fn remove(
    State(state): State<AppState>,
    ConnectInfo(connection): ConnectInfo<ConnectionInfo>,
    Path(name): Path<String>,
    headers: HeaderMap,
) -> Result<Json<RemovedConnection>, ApiError> {
    let removed = name.clone();
    on_connections(
        &state,
        &connection,
        &headers,
        move |connections, session| connections.remove(session, &name),
    )
    .await?;
    Ok(Json(RemovedConnection {
        name: removed,
        removed: true,
    }))
}
