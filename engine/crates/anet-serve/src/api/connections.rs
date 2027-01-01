//! `GET /v1/connections`, and `PUT` and `DELETE /v1/connections/{name}` (specs/0170, CNX-1):
//! the folders, databases and programs the site's models answer from. A program is looked at
//! again with `GET /v1/connections/{name}/program` and approved as it was shown with
//! `POST /v1/connections/{name}/approve` (CNX-9). A connection names a path of this machine, so
//! it is managed over the site's own socket only.

use super::{ApiError, AppState, parse_body};
use crate::connected_programs::ListedTool;
use crate::connections::{Connections, DescribedConnection, ProgramNow, WantedSource};
use crate::errors::ServeError;
use crate::peer::ConnectionInfo;
use anet_connections::{Contents, DocumentsState};
use anet_trust::{ConnectedProgram, ConnectionSource, ConnectionUsers, Session, Sha256Digest};
use axum::Json;
use axum::extract::{ConnectInfo, Path, State};
use axum::http::HeaderMap;
use bytes::Bytes;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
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
    /// A folder or a database file, given alone.
    #[serde(default)]
    path: Option<PathBuf>,
    /// A program with its arguments, given instead of a path.
    #[serde(default)]
    command: Option<Vec<String>>,
    /// Folders and files the program may read beside those in its command.
    #[serde(default)]
    reads: Vec<PathBuf>,
    /// Left out, a new connection is the caller's alone and an earlier one
    /// keeps its users.
    #[serde(default)]
    users: Option<Users>,
    /// Whether answers may prepare changes to it (specs/0177, CHG-1).
    #[serde(default)]
    may_change: bool,
}

impl WantedConnection {
    fn source(&mut self) -> Result<WantedSource, ServeError> {
        match (self.path.take(), self.command.take()) {
            (Some(path), None) if self.reads.is_empty() => Ok(WantedSource::Path(path)),
            (None, Some(command)) => Ok(WantedSource::Program {
                command,
                readable: std::mem::take(&mut self.reads),
            }),
            _ => Err(ServeError::Malformed(
                "a connection is either a path or a command, and only a command takes `reads`"
                    .to_string(),
            )),
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Approval {
    /// The fingerprint under which the program was shown.
    fingerprint: Sha256Digest,
}

#[derive(Debug, Serialize)]
pub(super) struct ShownConnection {
    name: String,
    kind: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    path: Option<PathBuf>,
    #[serde(flatten, skip_serializing_if = "Option::is_none")]
    program: Option<ShownProgram>,
    users: Users,
    may_change: bool,
    tools: Vec<ShownTool>,
    /// Why it cannot be used now.
    #[serde(skip_serializing_if = "Option::is_none")]
    problem: Option<String>,
    /// A new folder's files, counted once when it is connected.
    #[serde(skip_serializing_if = "Option::is_none")]
    files: Option<CountedFiles>,
    /// How far a folder's documents were read at the last look (specs/0200,
    /// FIL-12). Absent before the first look is over.
    #[serde(skip_serializing_if = "Option::is_none")]
    documents: Option<ShownDocuments>,
}

#[derive(Debug, Serialize)]
struct ShownDocuments {
    read: usize,
    waiting: usize,
    /// How many were left out, by the reason.
    left_out: BTreeMap<&'static str, usize>,
    all_looked_at: bool,
}

impl From<DocumentsState> for ShownDocuments {
    fn from(state: DocumentsState) -> Self {
        Self {
            read: state.read,
            waiting: state.waiting,
            left_out: state
                .left_out
                .into_iter()
                .map(|(reason, count)| (reason.as_str(), count))
                .collect(),
            all_looked_at: state.is_whole,
        }
    }
}

/// What an approval covers beside the tools.
#[derive(Debug, Serialize)]
struct ShownProgram {
    command: Vec<String>,
    reads: Vec<PathBuf>,
    /// The files whose contents were approved.
    files: Vec<PathBuf>,
    fingerprint: Sha256Digest,
}

impl From<ConnectedProgram> for ShownProgram {
    fn from(program: ConnectedProgram) -> Self {
        Self {
            fingerprint: program.fingerprint(),
            command: program.command,
            reads: program.readable,
            files: program.approved.files.into_keys().collect(),
        }
    }
}

/// A connected program as it is now.
#[derive(Debug, Serialize)]
pub(super) struct ShownProgramNow {
    name: String,
    #[serde(flatten)]
    program: ShownProgram,
    tools: Vec<ShownTool>,
    /// What is different from what was approved, one line each.
    changes: Vec<String>,
}

#[derive(Debug, Serialize)]
struct ShownTool {
    name: String,
    description: String,
    /// The JSON schema of a call's arguments, which a model reads too.
    parameters: Value,
    /// Why no model is offered it.
    #[serde(skip_serializing_if = "Option::is_none")]
    unavailable: Option<String>,
}

impl From<ListedTool> for ShownTool {
    fn from(listed: ListedTool) -> Self {
        Self {
            name: listed.tool.name,
            description: listed.tool.description,
            parameters: listed.tool.parameters,
            unavailable: listed.unavailable,
        }
    }
}

#[derive(Debug, Serialize)]
struct CountedFiles {
    text: usize,
    /// Files that begin as a document does, which are read ahead of any
    /// question (specs/0200, FIL-12).
    documents: usize,
    /// Whether this system can read them (specs/0200, FIL-9).
    documents_are_read: bool,
    other: usize,
    all_counted: bool,
    /// What the ignore rules of the folder's checkout left out, which is in
    /// neither count above (specs/0200, FIL-2, FIL-4).
    ignored_files: usize,
    ignored_folders: usize,
    rule_files_not_applied: usize,
    rules_above_not_read: bool,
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
        let (path, program) = match described.connection.source {
            ConnectionSource::Folder { path } | ConnectionSource::Database { path } => {
                (Some(path), None)
            }
            ConnectionSource::Program(program) => (None, Some(program.into())),
        };
        Self {
            name: described.name,
            kind,
            path,
            program,
            may_change: described.connection.may_change,
            users: described.connection.users.into(),
            tools: described.tools.into_iter().map(ShownTool::from).collect(),
            problem: described.problem.map(|problem| problem.to_string()),
            files: None,
            documents: described.documents.map(ShownDocuments::from),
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
    if !connection.is_over_own_socket() {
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
    let mut wanted: WantedConnection = parse_body(&body, &state.settings())?;
    let source = wanted.source()?;
    let (described, contents) = on_connections(
        &state,
        &connection,
        &headers,
        move |connections, session| {
            let users = wanted.users.map(ConnectionUsers::from);
            connections.set(session, &name, source, users, wanted.may_change)
        },
    )
    .await?;
    let files = match contents {
        Contents::Folder(folder) => Some(CountedFiles {
            text: folder.text_files,
            documents: folder.documents,
            documents_are_read: folder.are_documents_read,
            other: folder.other_files,
            all_counted: folder.is_whole,
            ignored_files: folder.left_out_by_rules.files,
            ignored_folders: folder.left_out_by_rules.folders,
            rule_files_not_applied: folder.left_out_by_rules.rule_files_not_applied,
            rules_above_not_read: folder.left_out_by_rules.rules_above_not_read,
        }),
        Contents::Database | Contents::Program => None,
    };
    Ok(Json(ShownConnection {
        files,
        ..described.into()
    }))
}

pub(super) async fn program_now(
    State(state): State<AppState>,
    ConnectInfo(connection): ConnectInfo<ConnectionInfo>,
    Path(name): Path<String>,
    headers: HeaderMap,
) -> Result<Json<ShownProgramNow>, ApiError> {
    let shown = name.clone();
    let ProgramNow {
        program,
        tools,
        changes,
    } = on_connections(
        &state,
        &connection,
        &headers,
        move |connections, session| connections.program_now(session, &name),
    )
    .await?;
    Ok(Json(ShownProgramNow {
        name: shown,
        program: program.into(),
        tools: tools.into_iter().map(ShownTool::from).collect(),
        changes,
    }))
}

pub(super) async fn approve(
    State(state): State<AppState>,
    ConnectInfo(connection): ConnectInfo<ConnectionInfo>,
    Path(name): Path<String>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Json<ShownConnection>, ApiError> {
    let approval: Approval = parse_body(&body, &state.settings())?;
    let described = on_connections(
        &state,
        &connection,
        &headers,
        move |connections, session| connections.approve(session, &name, approval.fingerprint),
    )
    .await?;
    Ok(Json(described.into()))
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
