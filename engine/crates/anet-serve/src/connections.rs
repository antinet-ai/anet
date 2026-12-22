//! The connections of a site as the service opens them (specs/0170, CNX-1): which paths may be
//! connected, and what each connection reads.

use crate::errors::ServeError;
use anet_connections::{
    CallError, CallLimits, CallResult, ConnectedSource, ConnectedTool, Contents, DatabaseProcess,
    Folder, ReaderProgram, StopSignal,
};
use anet_trust::{
    AccessControl, Action, Connection, ConnectionSource, ConnectionUse, ConnectionUsers, Resource,
    Session, Sha256Digest,
};
use serde_json::Value;
use std::collections::BTreeMap;
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

const DATABASE_FILE_START: &[u8] = b"SQLite format 3\0";
/// How long a look at a new connection's contents may take.
const TIME_TO_LOOK: Duration = Duration::from_secs(15);

pub struct ConnectionsConfig {
    /// The program that reads a connected database in a process of its own.
    pub database_reader: ReaderProgram,
    /// The site's own files and folders, which no connection may reach,
    /// beside the folders the service was opened with.
    pub site_files: Vec<PathBuf>,
}

/// Why a path cannot be connected, or a connection cannot be used now.
#[derive(Debug, thiserror::Error)]
pub enum ConnectionProblem {
    #[error(
        "The service cannot open it ({0}). The service reads files as the computer account it runs under, so that account must be allowed to read this one; a service installed on Linux never sees /home, so there the folder has to be somewhere else, such as /srv"
    )]
    CannotOpen(io::ErrorKind),
    #[error(
        "It holds anet's own files, which no model may read; connect a folder inside it instead, such as Documents"
    )]
    HoldsSiteFiles,
    #[error("It is among anet's own files, which no model may read")]
    AmongSiteFiles,
    #[error("Only a folder or a SQLite database file can be connected, and it is neither")]
    NeitherFolderNorDatabase,
    #[error("The whole path is needed, in characters that are valid text")]
    PathNotUsable,
    #[error("Its path now leads to something else; disconnect it and connect it again")]
    LeadsElsewhere,
    #[error("It cannot be used: {0}")]
    Unusable(CallError),
}

impl ConnectionProblem {
    pub(crate) fn is_ours(&self) -> bool {
        matches!(self, Self::Unusable(CallError::ReaderFailed(_)))
    }
}

/// Why a call to a connection gave nothing.
#[derive(Debug, thiserror::Error)]
pub enum ReadFailure {
    #[error("this connection was removed, or is no longer for this caller")]
    Gone,
    #[error("the connection cannot be used now. {0}")]
    Problem(ConnectionProblem),
    #[error(transparent)]
    Call(CallError),
}

impl ReadFailure {
    /// The outcome as the security log names it, which says nothing of what
    /// was asked or read (CNX-13).
    fn outcome(&self) -> &'static str {
        match self {
            Self::Gone => "connection_gone",
            Self::Problem(_) => "connection_unusable",
            Self::Call(CallError::TimedOut) => "timed_out",
            Self::Call(CallError::Stopped) => "stopped",
            Self::Call(_) => "failed",
        }
    }
}

/// A connection, what a model may call on it, and what is wrong with it.
pub struct DescribedConnection {
    pub name: String,
    pub connection: Connection,
    pub tools: Vec<ConnectedTool>,
    pub problem: Option<ConnectionProblem>,
}

pub struct Connections {
    access: Arc<AccessControl>,
    database_reader: ReaderProgram,
    site_files: Vec<PathBuf>,
}

impl Connections {
    pub(crate) fn new(
        access: Arc<AccessControl>,
        config: ConnectionsConfig,
    ) -> Result<Self, ServeError> {
        let site_files = config
            .site_files
            .into_iter()
            .map(|path| {
                path.canonicalize()
                    .map_err(ServeError::io("resolve the site's own path", &path))
            })
            .collect::<Result<_, _>>()?;
        Ok(Self {
            access,
            database_reader: config.database_reader,
            site_files,
        })
    }

    /// Adds a connection, or changes who may use one. Without `users`, a new
    /// connection is for the person who adds it and an earlier one stays as
    /// it is.
    pub fn set(
        &self,
        session: &Session,
        name: &str,
        path: &Path,
        users: Option<ConnectionUsers>,
    ) -> Result<(DescribedConnection, Contents), ServeError> {
        // Asked before the path is touched, so a refusal says nothing of it.
        self.access
            .authorize(session, Action::ManageConnections, Resource::Engine)?;
        let source = self.recognise(path)?;
        let reader = self.reader_of(&source);
        let contents = reader
            .contents(&StopSignal::after(TIME_TO_LOOK))
            .map_err(ConnectionProblem::Unusable)?;
        let users = match users {
            Some(users) => users,
            None => match self.access.connections(session)?.remove(name) {
                Some(earlier) => earlier.users,
                None => ConnectionUsers::Named([session.principal().to_string()].into()),
            },
        };
        let connection = self.access.set_connection(session, name, source, users)?;
        let described = DescribedConnection {
            name: name.to_string(),
            connection,
            tools: reader.tools(),
            problem: None,
        };
        Ok((described, contents))
    }

    pub fn list(&self, session: &Session) -> Result<Vec<DescribedConnection>, ServeError> {
        let connections = self.access.connections(session)?;
        Ok(connections
            .into_iter()
            .map(|(name, connection)| DescribedConnection {
                name,
                tools: self.reader_of(&connection.source).tools(),
                problem: self.problem_of(&connection.source),
                connection,
            })
            .collect())
    }

    pub fn remove(&self, session: &Session, name: &str) -> Result<(), ServeError> {
        Ok(self.access.remove_connection(session, name)?)
    }

    /// The connections this caller may use, by name.
    pub(crate) fn usable(
        &self,
        session: &Session,
    ) -> Result<BTreeMap<String, ConnectedSource>, ServeError> {
        Ok(self
            .access
            .usable_connections(session)?
            .into_iter()
            .map(|(name, connection)| (name, self.reader_of(&connection.source)))
            .collect())
    }

    /// Runs one call and records it (CNX-13). Whether the caller may use the
    /// connection, and whether it still is what was connected, is asked anew
    /// for every call, since an answer can outlast either. The outer error is
    /// the engine's own.
    pub(crate) fn read(
        &self,
        session: &Session,
        name: &str,
        tool: &str,
        arguments: &Value,
        limits: &CallLimits,
    ) -> Result<Result<CallResult, ReadFailure>, ServeError> {
        let started = Instant::now();
        let read = match self.access.usable_connections(session)?.remove(name) {
            None => Err(ReadFailure::Gone),
            Some(connection) => match self.problem_of(&connection.source) {
                Some(problem) => Err(ReadFailure::Problem(problem)),
                None => self
                    .reader_of(&connection.source)
                    .call(tool, arguments, limits)
                    .map_err(ReadFailure::Call),
            },
        };
        let (result, result_bytes, outcome) = match &read {
            Ok(result) => (result.digest(), result.text.len(), "answered"),
            Err(failure) => (Sha256Digest::of_bytes(&[]), 0, failure.outcome()),
        };
        self.access.record_connection_use(
            session,
            &ConnectionUse {
                connection: name,
                tool,
                arguments: Sha256Digest::of_bytes(arguments.to_string().as_bytes()),
                result,
                result_bytes,
                took: started.elapsed(),
                outcome,
            },
        )?;
        Ok(read)
    }

    fn problem_of(&self, source: &ConnectionSource) -> Option<ConnectionProblem> {
        let (ConnectionSource::Folder { path } | ConnectionSource::Database { path }) = source;
        match self.recognise(path) {
            Err(problem) => Some(problem),
            Ok(found) if found != *source => Some(ConnectionProblem::LeadsElsewhere),
            Ok(_) => None,
        }
    }

    fn reader_of(&self, source: &ConnectionSource) -> ConnectedSource {
        match source {
            ConnectionSource::Folder { path } => ConnectedSource::Folder(Folder::new(path.clone())),
            ConnectionSource::Database { path } => ConnectedSource::Database(DatabaseProcess::new(
                self.database_reader.clone(),
                path.clone(),
            )),
        }
    }

    /// What `path` leads to, where that may be connected.
    fn recognise(&self, path: &Path) -> Result<ConnectionSource, ConnectionProblem> {
        let cannot_open = |error: io::Error| ConnectionProblem::CannotOpen(error.kind());
        if !path.is_absolute() {
            return Err(ConnectionProblem::PathNotUsable);
        }
        let path = path.canonicalize().map_err(cannot_open)?;
        if path.to_str().is_none() {
            return Err(ConnectionProblem::PathNotUsable);
        }
        for site_file in &self.site_files {
            if is_within(site_file, &path).map_err(cannot_open)? {
                return Err(ConnectionProblem::HoldsSiteFiles);
            }
            if is_within(&path, site_file).map_err(cannot_open)? {
                return Err(ConnectionProblem::AmongSiteFiles);
            }
        }
        let metadata = path.metadata().map_err(cannot_open)?;
        if metadata.is_dir() {
            std::fs::read_dir(&path).map_err(cannot_open)?;
            return Ok(ConnectionSource::Folder { path });
        }
        if metadata.is_file() && starts_as_database(&path).map_err(cannot_open)? {
            return Ok(ConnectionSource::Database { path });
        }
        Err(ConnectionProblem::NeitherFolderNorDatabase)
    }
}

fn starts_as_database(path: &Path) -> io::Result<bool> {
    let mut start = Vec::with_capacity(DATABASE_FILE_START.len());
    std::fs::File::open(path)?
        .take(DATABASE_FILE_START.len() as u64)
        .read_to_end(&mut start)?;
    Ok(start == DATABASE_FILE_START)
}

/// Whether `inner` is `outer` or lies inside it. Folders are compared by
/// their identity, since one folder can have several spellings.
fn is_within(inner: &Path, outer: &Path) -> io::Result<bool> {
    for ancestor in inner.ancestors() {
        if is_same_file(ancestor, outer)? {
            return Ok(true);
        }
    }
    Ok(false)
}

#[cfg(unix)]
fn is_same_file(one: &Path, other: &Path) -> io::Result<bool> {
    use std::os::unix::fs::MetadataExt;
    let (one, other) = (one.metadata()?, other.metadata()?);
    Ok((one.dev(), one.ino()) == (other.dev(), other.ino()))
}

/// Both are resolved paths, which Windows gives in one spelling.
#[cfg(windows)]
fn is_same_file(one: &Path, other: &Path) -> io::Result<bool> {
    Ok(one == other)
}
