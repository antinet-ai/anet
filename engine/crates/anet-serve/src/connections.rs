//! The connections of a site as the service opens them (specs/0170, CNX-1): which paths may be
//! connected, and what each connection reads.

pub use crate::connection_problems::{ConnectionProblem, ReadFailure};

use crate::connected_programs::{ListedTool, changes, listed_tools};
use crate::errors::ServeError;
use anet_connections::{
    CallError, CallLimits, CallResult, ConnectedPrograms, ConnectedSource, ConnectedTool, Contents,
    DatabaseProcess, Folder, HelperProgram, ProgramCap, StopSignal, readable_places,
};
use anet_trust::errors::AccessError;
use anet_trust::{
    AccessControl, Action, ConnectedProgram, Connection, ConnectionSource, ConnectionUse,
    ConnectionUsers, Resource, Session, Sha256Digest,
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
    pub database_reader: HelperProgram,
    /// The program that starts a connected program and ends all it leaves.
    pub program_keeper: HelperProgram,
    /// What each connected program may use, where nothing caps the service
    /// with all its processes.
    pub program_cap: Option<ProgramCap>,
    /// The site's own files and folders, which no connection may reach,
    /// beside the folders the service was opened with.
    pub site_files: Vec<PathBuf>,
}

/// A connection, what a model may call on it, and what is wrong with it.
pub struct DescribedConnection {
    pub name: String,
    pub connection: Connection,
    pub tools: Vec<ListedTool>,
    pub problem: Option<ConnectionProblem>,
}

/// What a connection is asked to be.
pub enum WantedSource {
    Path(PathBuf),
    Program {
        /// The program's whole path and its arguments.
        command: Vec<String>,
        /// Folders and files it may read beside those its command names.
        readable: Vec<PathBuf>,
    },
}

/// A connected program beside what was approved of it.
pub struct ProgramNow {
    pub program: ConnectedProgram,
    pub tools: Vec<ListedTool>,
    pub changes: Vec<String>,
}

pub struct Connections {
    access: Arc<AccessControl>,
    database_reader: HelperProgram,
    programs: ConnectedPrograms,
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
            programs: ConnectedPrograms::new(config.program_keeper, config.program_cap),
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
        wanted: WantedSource,
        users: Option<ConnectionUsers>,
    ) -> Result<(DescribedConnection, Contents), ServeError> {
        // Asked before anything is touched, so a refusal says nothing of it.
        self.access
            .authorize(session, Action::ManageConnections, Resource::Engine)?;
        let earlier = self.access.connections(session)?.remove(name);
        let (source, contents) = match wanted {
            WantedSource::Path(path) => {
                let source = self.recognise(&path)?;
                let contents = self
                    .reader_of(&source)
                    .contents(&StopSignal::after(TIME_TO_LOOK))
                    .map_err(ConnectionProblem::Unusable)?;
                (source, contents)
            }
            WantedSource::Program { command, readable } => {
                let program = self.look_at_program(command, readable)?;
                // Connecting a program again must not pass over a change unseen.
                if let Some(ConnectionSource::Program(approved)) =
                    earlier.as_ref().map(|earlier| &earlier.source)
                    && (&approved.command, &approved.readable)
                        == (&program.command, &program.readable)
                    && approved.approved != program.approved
                {
                    return Err(ConnectionProblem::Changed.into());
                }
                (ConnectionSource::Program(program), Contents::Program)
            }
        };
        // Asked again, since the look at a program takes a while.
        let earlier = self.access.connections(session)?.remove(name);
        let users = match (users, earlier) {
            (Some(users), _) => users,
            (None, Some(earlier)) => earlier.users,
            (None, None) => ConnectionUsers::Named([session.principal().to_string()].into()),
        };
        let described = self.keep(session, name, source, users)?;
        Ok((described, contents))
    }

    /// Starts a connected program and says how it differs from what was
    /// approved.
    pub fn program_now(&self, session: &Session, name: &str) -> Result<ProgramNow, ServeError> {
        self.access
            .authorize(session, Action::ManageConnections, Resource::Engine)?;
        let connection = self
            .access
            .connections(session)?
            .remove(name)
            .ok_or_else(|| AccessError::UnknownConnection(name.to_string()))?;
        let ConnectionSource::Program(approved) = connection.source else {
            return Err(ConnectionProblem::NotAProgram.into());
        };
        let approved_as = approved.fingerprint();
        let program = self.look_at_program(approved.command, approved.readable)?;
        let mut changes = changes(&approved.approved, &program.approved);
        if changes.is_empty() && program.fingerprint() != approved_as {
            changes.push("the order in which it writes a tool's details".to_string());
        }
        Ok(ProgramNow {
            changes,
            tools: listed_tools(&program.approved, &self.access.settings().serve),
            program,
        })
    }

    /// Approves a connected program as it was shown under `fingerprint`, if
    /// it still is that.
    pub fn approve(
        &self,
        session: &Session,
        name: &str,
        fingerprint: Sha256Digest,
    ) -> Result<DescribedConnection, ServeError> {
        let now = self.program_now(session, name)?;
        if now.program.fingerprint() != fingerprint {
            return Err(ConnectionProblem::ChangedAgain.into());
        }
        let users = self
            .access
            .connections(session)?
            .remove(name)
            .ok_or_else(|| AccessError::UnknownConnection(name.to_string()))?
            .users;
        let source = ConnectionSource::Program(now.program);
        self.keep(session, name, source, users)
    }

    /// Records what the owner has just looked at. A program starts anew
    /// then, whatever was found out about it before.
    fn keep(
        &self,
        session: &Session,
        name: &str,
        source: ConnectionSource,
        users: ConnectionUsers,
    ) -> Result<DescribedConnection, ServeError> {
        let connection = self.access.set_connection(session, name, source, users)?;
        self.end_unconnected_programs(session)?;
        if let ConnectionSource::Program(program) = &connection.source {
            self.programs.forget(program);
        }
        Ok(self.describe(name.to_string(), connection))
    }

    fn look_at_program(
        &self,
        command: Vec<String>,
        readable: Vec<PathBuf>,
    ) -> Result<ConnectedProgram, ConnectionProblem> {
        let cannot_open = |error: io::Error| ConnectionProblem::CannotOpen(error.kind());
        if command
            .first()
            .is_none_or(|program| !Path::new(program).is_absolute())
        {
            return Err(ConnectionProblem::PathNotUsable);
        }
        let readable = readable
            .iter()
            .map(|path| {
                let path = self.outside_the_site(path)?;
                std::fs::File::open(&path).map_err(cannot_open)?;
                Ok(path)
            })
            .collect::<Result<Vec<_>, ConnectionProblem>>()?;
        self.check_places(&command, &readable)?;
        self.programs
            .look_at(command, readable, &StopSignal::after(TIME_TO_LOOK))
            .map_err(ConnectionProblem::of_program)
    }

    /// Refuses a program that could read the site's own files, whether they
    /// were named for it or lie in its installation.
    fn check_places(
        &self,
        command: &[String],
        readable: &[PathBuf],
    ) -> Result<(), ConnectionProblem> {
        let places = readable_places(command, readable)
            .map_err(|error| ConnectionProblem::CannotOpen(error.kind()))?;
        for place in places {
            self.outside_the_site(&place)?;
        }
        Ok(())
    }

    fn end_unconnected_programs(&self, session: &Session) -> Result<(), ServeError> {
        let connections = self.access.connections(session)?;
        self.programs
            .keep_only(
                connections
                    .values()
                    .filter_map(|connection| match &connection.source {
                        ConnectionSource::Program(program) => Some(program),
                        _ => None,
                    }),
            );
        Ok(())
    }

    fn describe(&self, name: String, connection: Connection) -> DescribedConnection {
        DescribedConnection {
            name,
            tools: self.tools_of(&connection.source),
            problem: self.problem_of(&connection.source),
            connection,
        }
    }

    fn tools_of(&self, source: &ConnectionSource) -> Vec<ListedTool> {
        match source {
            ConnectionSource::Program(program) => {
                listed_tools(&program.approved, &self.access.settings().serve)
            }
            other => self
                .reader_of(other)
                .tools()
                .into_iter()
                .map(ListedTool::from)
                .collect(),
        }
    }

    /// The tools a model may be offered, which are none while the connection
    /// waits for an approval.
    fn offered_tools(&self, source: &ConnectionSource) -> Vec<ConnectedTool> {
        if let ConnectionSource::Program(program) = source
            && self.programs.open(program).has_changed()
        {
            return Vec::new();
        }
        self.tools_of(source)
            .into_iter()
            .filter(|listed| listed.unavailable.is_none())
            .map(|listed| listed.tool)
            .collect()
    }

    pub fn list(&self, session: &Session) -> Result<Vec<DescribedConnection>, ServeError> {
        let connections = self.access.connections(session)?;
        Ok(connections
            .into_iter()
            .map(|(name, connection)| {
                let mut described = self.describe(name, connection);
                if described.problem.is_none()
                    && let ConnectionSource::Program(program) = &described.connection.source
                {
                    let stop = StopSignal::after(TIME_TO_LOOK);
                    described.problem = match self.programs.open(program).check_files(&stop) {
                        Ok(()) => None,
                        Err(CallError::ProgramChanged) => Some(ConnectionProblem::Changed),
                        Err(error) => Some(ConnectionProblem::Unusable(error)),
                    };
                }
                described
            })
            .collect())
    }

    pub fn remove(&self, session: &Session, name: &str) -> Result<(), ServeError> {
        self.access.remove_connection(session, name)?;
        self.end_unconnected_programs(session)
    }

    /// Whether this caller may use a connection that may have tools for a
    /// model. It looks at none of them, so it can be asked for every request.
    pub(crate) fn has_usable(&self, session: &Session) -> Result<bool, ServeError> {
        Ok(self
            .access
            .usable_connections(session)?
            .values()
            .any(|connection| match &connection.source {
                ConnectionSource::Program(program) => !self.programs.open(program).has_changed(),
                ConnectionSource::Folder { .. } | ConnectionSource::Database { .. } => true,
            }))
    }

    /// What each connection this caller may use lets a model call.
    pub(crate) fn usable(
        &self,
        session: &Session,
    ) -> Result<BTreeMap<String, Vec<ConnectedTool>>, ServeError> {
        Ok(self
            .access
            .usable_connections(session)?
            .into_iter()
            .map(|(name, connection)| (name, self.offered_tools(&connection.source)))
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
        let connection = self.access.usable_connections(session)?.remove(name);
        let asked_of = connection
            .as_ref()
            .map(|connection| connection.source.clone());
        let mut read = match connection {
            None => Err(ReadFailure::Gone),
            Some(connection) => match self.problem_of(&connection.source) {
                Some(problem) => Err(ReadFailure::Problem(problem)),
                None if !self
                    .offered_tools(&connection.source)
                    .iter()
                    .any(|offered| offered.name == tool) =>
                {
                    Err(ReadFailure::Call(CallError::UnknownTool))
                }
                None => {
                    let reader = self.reader_of(&connection.source);
                    // Asked once the program is among those that a removal ends.
                    if self.access.is_connected_to(&connection.source) {
                        reader
                            .call(tool, arguments, limits)
                            .map_err(ReadFailure::Call)
                    } else {
                        Err(ReadFailure::Gone)
                    }
                }
            },
        };
        if let Some(source) = &asked_of
            && !self.access.is_connected_to(source)
        {
            read = Err(ReadFailure::Gone);
            // The call can have started the program just after its connection was removed or
            // approved anew, when what ends such programs had already looked.
            if let ConnectionSource::Program(program) = source {
                self.programs.forget(program);
            }
        }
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
        let path = match source {
            ConnectionSource::Folder { path } | ConnectionSource::Database { path } => path,
            ConnectionSource::Program(program) => {
                if self.programs.open(program).has_changed() {
                    return Some(ConnectionProblem::Changed);
                }
                return self.check_places(&program.command, &program.readable).err();
            }
        };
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
            ConnectionSource::Program(program) => {
                ConnectedSource::Program(self.programs.open(program))
            }
        }
    }

    /// The resolved path, where no file of the site's own is there.
    fn outside_the_site(&self, path: &Path) -> Result<PathBuf, ConnectionProblem> {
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
        Ok(path)
    }

    /// What `path` leads to, where that may be connected.
    fn recognise(&self, path: &Path) -> Result<ConnectionSource, ConnectionProblem> {
        let cannot_open = |error: io::Error| ConnectionProblem::CannotOpen(error.kind());
        let path = self.outside_the_site(path)?;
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
