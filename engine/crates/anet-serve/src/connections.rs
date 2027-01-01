//! The connections of a site as the service opens them (specs/0170, CNX-1): which paths may be
//! connected, and what each connection reads.

pub use crate::connection_problems::{ConnectionProblem, ReadFailure};

mod changing;

use crate::answer_drafts::AnswerDrafts;
use crate::connected_programs::{ListedTool, changes, listed_tools};
use crate::errors::ServeError;
use crate::folder_descriptions::{FolderDescriptions, TIME_TO_LOOK};
use crate::same_place::is_within;
use crate::site_changes::SiteChanges;
use crate::site_documents::SiteDocuments;
use anet_connections::{
    CallError, ConnectedPrograms, ConnectedSource, ConnectedTool, Contents, DatabaseProcess,
    DocumentsState, Folder, HelperProgram, ProgramCap, StopSignal, readable_places,
};
use anet_host::EngineBudget;
use anet_trust::errors::AccessError;
use anet_trust::{
    AccessControl, Action, ConnectedProgram, Connection, ConnectionSource, ConnectionUsers,
    Resource, Session, Sha256Digest,
};
use std::collections::{BTreeMap, BTreeSet};
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// What the evidence and the security log call the tables of a conversation
/// (specs/0186, TQA-11). No connection can have a name with spaces.
pub(crate) const THE_CONVERSATION: &str = "this conversation";

const DATABASE_FILE_START: &[u8] = b"SQLite format 3\0";

pub struct ConnectionsConfig {
    /// The program that reads a connected database in a process of its own.
    pub database_reader: HelperProgram,
    /// The program that reads one document of a connected folder in a
    /// process of its own (specs/0200, FIL-9).
    pub document_reader: HelperProgram,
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
    /// How far a folder's documents were read at the last look, where it was
    /// looked at (specs/0200, FIL-12).
    pub documents: Option<DocumentsState>,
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

/// What a model may be offered of the connections a caller may use.
#[derive(Default)]
pub(crate) struct UsableTools {
    pub tools: BTreeMap<String, Vec<ConnectedTool>>,
    pub drafts: AnswerDrafts,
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
    changes: SiteChanges,
    /// What each connected folder holds, as its tools say it (specs/0201,
    /// WIC-3).
    descriptions: Arc<FolderDescriptions>,
    /// The text of each connected folder's documents (specs/0200, FIL-11).
    documents: Arc<SiteDocuments>,
}

impl Connections {
    pub(crate) fn new(
        access: Arc<AccessControl>,
        config: ConnectionsConfig,
        changes: SiteChanges,
        budget: Arc<EngineBudget>,
    ) -> Result<Self, ServeError> {
        let site_files = config
            .site_files
            .into_iter()
            .map(|path| {
                path.canonicalize()
                    .map_err(ServeError::io("resolve the site's own path", &path))
            })
            .collect::<Result<_, _>>()?;
        let descriptions = FolderDescriptions::new();
        // The service starts without waiting for the look at every folder.
        descriptions.look_in_background(access.connected_folders().into_iter().collect())?;
        let documents = SiteDocuments::new(Arc::clone(&access), config.document_reader, budget);
        documents.read_ahead(access.connected_folders_by_name())?;
        Ok(Self {
            access,
            database_reader: config.database_reader,
            programs: ConnectedPrograms::new(config.program_keeper, config.program_cap),
            site_files,
            changes,
            descriptions,
            documents,
        })
    }

    /// The changes answers prepared to what is connected.
    pub fn changes(&self) -> &SiteChanges {
        &self.changes
    }

    /// Adds a connection, or changes who may use one. Without `users`, a new
    /// connection is for the person who adds it and an earlier one keeps its
    /// own. Whether it may change is as asked for each time (specs/0177,
    /// CHG-1).
    pub fn set(
        &self,
        session: &Session,
        name: &str,
        wanted: WantedSource,
        users: Option<ConnectionUsers>,
        may_change: bool,
    ) -> Result<(DescribedConnection, Contents), ServeError> {
        // Asked before anything is touched, so a refusal says nothing of it.
        self.access
            .authorize(session, Action::ManageConnections, Resource::Engine)?;
        let earlier = self.access.connections(session)?.remove(name);
        let mut described_folder = None;
        let (source, contents) = match wanted {
            WantedSource::Path(path) => {
                let source = self.recognise(&path)?;
                if may_change {
                    self.check_may_change(session, &source)?;
                }
                let stop = StopSignal::after(TIME_TO_LOOK);
                let contents = match &source {
                    ConnectionSource::Folder { path } => {
                        let (contents, description) = Folder::new(path.clone())
                            .described_contents(&stop)
                            .map_err(ConnectionProblem::Unusable)?;
                        described_folder = Some((path.clone(), description));
                        Contents::Folder(contents)
                    }
                    _ => self
                        .reader_of(&source)
                        .contents(&stop)
                        .map_err(ConnectionProblem::Unusable)?,
                };
                (source, contents)
            }
            WantedSource::Program { command, readable } => {
                if may_change {
                    return Err(ConnectionProblem::OnlyFoldersChange.into());
                }
                self.check_starts_from_nothing_changeable(session, &command)?;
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
        let wanted = Connection {
            source,
            users,
            may_change,
        };
        let kept = self.keep(session, name, wanted)?;
        // The name may have stood for another folder before.
        self.documents
            .keep_only(&self.access.connected_folders_by_name());
        if let Some((folder, description)) = described_folder {
            self.descriptions.keep(&folder, description);
            self.documents
                .read_ahead([(name.to_string(), folder.clone())])?;
        }
        Ok((self.describe(name.to_string(), kept.connection), contents))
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
        let connected = self
            .access
            .connections(session)?
            .remove(name)
            .ok_or_else(|| AccessError::UnknownConnection(name.to_string()))?;
        let approved = Connection {
            source: ConnectionSource::Program(now.program),
            ..connected
        };
        self.keep(session, name, approved)
    }

    /// Records what the owner has just looked at. A program starts anew
    /// then, whatever was found out about it before.
    fn keep(
        &self,
        session: &Session,
        name: &str,
        wanted: Connection,
    ) -> Result<DescribedConnection, ServeError> {
        let connection = self.access.set_connection(session, name, wanted)?;
        self.end_unconnected_programs(session)?;
        self.changes.tidy()?;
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
            tools: self.tools_of(&connection.source, connection.may_change),
            problem: self.problem_of(&connection.source),
            documents: match &connection.source {
                ConnectionSource::Folder { path } => self.documents.seen(&name, path),
                ConnectionSource::Database { .. } | ConnectionSource::Program(_) => None,
            },
            name,
            connection,
        }
    }

    fn tools_of(&self, source: &ConnectionSource, may_change: bool) -> Vec<ListedTool> {
        if let ConnectionSource::Program(program) = source {
            return listed_tools(&program.approved, &self.access.settings().serve);
        }
        let reader = self.reader_of(source);
        let mut tools = reader.tools();
        if may_change {
            tools.extend(reader.changing_tools());
        }
        tools.into_iter().map(ListedTool::from).collect()
    }

    /// The tools a model may be offered, which are none while the connection
    /// waits for an approval.
    fn offered_tools(&self, source: &ConnectionSource, may_change: bool) -> Vec<ConnectedTool> {
        if let ConnectionSource::Program(program) = source
            && self.programs.open(program).has_changed()
        {
            return Vec::new();
        }
        self.tools_of(source, may_change)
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
        self.descriptions
            .keep_only(&self.access.connected_folders());
        self.documents
            .keep_only(&self.access.connected_folders_by_name());
        self.changes.tidy()?;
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

    /// The connections this caller may use that have a tool for a model.
    pub(crate) fn usable_with_tools(&self, session: &Session) -> Result<Vec<String>, ServeError> {
        let with_tools = self.usable(session)?.tools.into_iter();
        Ok(with_tools
            .filter(|(_, tools)| !tools.is_empty())
            .map(|(connection, _)| connection)
            .collect())
    }

    /// What each connection this caller may use lets a model call, and where
    /// the answer gathers the changes it prepares.
    pub(crate) fn usable(&self, session: &Session) -> Result<UsableTools, ServeError> {
        let mut tools = BTreeMap::new();
        let mut changing = BTreeMap::new();
        for (name, connection) in self.access.usable_connections(session)? {
            if let ConnectionSource::Folder { path } = &connection.source {
                self.descriptions.be_ready_for_a_request(path)?;
            }
            let may_change = self.changes.may_prepare(session, &name, &connection)?;
            if may_change {
                let its_tools = self.reader_of(&connection.source).changing_tools();
                let names: BTreeSet<String> = its_tools.into_iter().map(|tool| tool.name).collect();
                changing.insert(name.clone(), names);
            }
            tools.insert(name, self.offered_tools(&connection.source, may_change));
        }
        Ok(UsableTools {
            tools,
            drafts: AnswerDrafts::new(changing),
        })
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

    /// What reads the connection `name` for a call: as [`Self::reader_of`],
    /// and a folder with the text of its documents.
    fn reader_of_connection(&self, name: &str, source: &ConnectionSource) -> ConnectedSource {
        match source {
            ConnectionSource::Folder { path } => ConnectedSource::Folder(
                Folder::new(path.clone())
                    .described_as(self.descriptions.kept(path))
                    .reading_documents_with(self.documents.texts_of(name, path)),
            ),
            ConnectionSource::Database { .. } | ConnectionSource::Program(_) => {
                self.reader_of(source)
            }
        }
    }

    /// After a call has looked at a folder: writes down the documents it
    /// left unread, and reads ahead where a search found a document that is
    /// new or has changed since the last look.
    fn look_at_documents_after_a_call(
        &self,
        name: &str,
        source: &ConnectionSource,
    ) -> Result<(), ServeError> {
        let ConnectionSource::Folder { path } = source else {
            return Ok(());
        };
        let texts = self.documents.texts_of(name, path);
        self.documents.record_left_out(name, &texts);
        if !texts.take_has_waiting() {
            return Ok(());
        }
        self.documents
            .read_ahead([(name.to_string(), path.clone())])
    }

    fn reader_of(&self, source: &ConnectionSource) -> ConnectedSource {
        match source {
            ConnectionSource::Folder { path } => ConnectedSource::Folder(
                Folder::new(path.clone()).described_as(self.descriptions.kept(path)),
            ),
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
