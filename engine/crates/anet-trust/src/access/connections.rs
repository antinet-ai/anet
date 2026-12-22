//! The folders and databases a site lets its models answer from, and who may
//! use each (specs/0170, CNX-1, CNX-13, CNX-14).

use super::actions::{Action, Resource, ResourceEntity};
use super::policy::Outcome;
use super::principals::PrincipalTable;
use super::roles::PrincipalKind;
use super::sessions::{Session, SiteProfile};
use super::{AccessControl, SOURCE, State, store};
use crate::Sha256Digest;
use crate::errors::AccessError;
use crate::security_log::{SecurityEvent, SecurityEventKind};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::time::Duration;

const CONNECTIONS_FORMAT_VERSION: u32 = 1;
const MAX_CONNECTIONS: usize = 64;
const MAX_CONNECTION_NAME_BYTES: usize = 64;

/// What a connection reads, by its resolved path.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, tag = "kind", rename_all = "snake_case")]
pub enum ConnectionSource {
    Folder { path: PathBuf },
    Database { path: PathBuf },
}

impl ConnectionSource {
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Folder { .. } => "folder",
            Self::Database { .. } => "database",
        }
    }
}

/// Who may use a connection. On a personal site its owner always may.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConnectionUsers {
    Everyone,
    /// People and programs, by the names they have on the site.
    Named(BTreeSet<String>),
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Connection {
    pub source: ConnectionSource,
    pub users: ConnectionUsers,
}

impl Connection {
    /// The connection as the rules see it.
    pub(super) fn to_entity(&self, name: &str, principals: &PrincipalTable) -> ResourceEntity {
        let mut people = Vec::new();
        let mut programs = Vec::new();
        if let ConnectionUsers::Named(names) = &self.users {
            for user in names {
                match principals.get(user).map(|record| record.kind) {
                    Some(PrincipalKind::Person) => people.push(user.clone()),
                    Some(PrincipalKind::Program) => programs.push(user.clone()),
                    None => {}
                }
            }
        }
        ResourceEntity::Connection {
            name: name.to_string(),
            is_for_everyone: self.users == ConnectionUsers::Everyone,
            people,
            programs,
        }
    }
}

/// One call to a connection, as the log keeps it: digests and sizes, and
/// nothing that was asked or read (CNX-13).
#[derive(Clone, Debug)]
pub struct ConnectionUse<'call> {
    pub connection: &'call str,
    pub tool: &'call str,
    pub arguments: Sha256Digest,
    pub result: Sha256Digest,
    pub result_bytes: usize,
    pub took: Duration,
    /// A name for how it ended, such as `answered` or `timed_out`.
    pub outcome: &'static str,
}

#[derive(Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct ConnectionTable {
    format_version: u32,
    connections: BTreeMap<String, Connection>,
}

impl ConnectionTable {
    pub(super) fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let table: Self = serde_json::from_slice(bytes).map_err(|error| error.to_string())?;
        if table.format_version != CONNECTIONS_FORMAT_VERSION {
            return Err(format!(
                "format version {} is not {CONNECTIONS_FORMAT_VERSION}",
                table.format_version
            ));
        }
        Ok(table)
    }

    fn to_bytes(&self) -> Result<Vec<u8>, serde_json::Error> {
        serde_json::to_vec_pretty(&Self {
            format_version: CONNECTIONS_FORMAT_VERSION,
            connections: self.connections.clone(),
        })
    }

    pub(super) fn get(&self, name: &str) -> Option<&Connection> {
        self.connections.get(name)
    }
}

fn validate_name(name: &str) -> Result<(), AccessError> {
    let is_allowed = |byte: u8| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'-';
    if (1..=MAX_CONNECTION_NAME_BYTES).contains(&name.len()) && name.bytes().all(is_allowed) {
        return Ok(());
    }
    Err(AccessError::InvalidConnectionName(name.to_string()))
}

impl AccessControl {
    /// Adds a connection, or changes who may use the one that already reads
    /// `source` under this name. Answers the connection as it now is.
    pub fn set_connection(
        &self,
        session: &Session,
        name: &str,
        source: ConnectionSource,
        users: ConnectionUsers,
    ) -> Result<Connection, AccessError> {
        self.authorize(session, Action::ManageConnections, Resource::Engine)?;
        validate_name(name)?;
        let mut state = self.lock_state();
        let users = match users {
            ConnectionUsers::Everyone => ConnectionUsers::Everyone,
            ConnectionUsers::Named(mut names) => {
                if state.settings.profile == SiteProfile::Personal {
                    names.insert(session.principal().to_string());
                }
                if let Some(unknown) = names
                    .iter()
                    .find(|user| state.principals.get(user).is_none())
                {
                    return Err(AccessError::UnknownPrincipal(unknown.clone()));
                }
                ConnectionUsers::Named(names)
            }
        };
        let connection = Connection { source, users };
        let kind = match state.connections.get(name) {
            Some(earlier) if *earlier == connection => return Ok(connection),
            Some(earlier) if earlier.source != connection.source => {
                return Err(AccessError::ConnectionExists(name.to_string()));
            }
            Some(_) => SecurityEventKind::ConnectionChanged,
            None if state.connections.connections.len() >= MAX_CONNECTIONS => {
                return Err(AccessError::TooManyConnections(MAX_CONNECTIONS));
            }
            None => SecurityEventKind::ConnectionAdded,
        };
        self.change_connections(&mut state, |connections| {
            connections.insert(name.to_string(), connection.clone());
        })?;
        self.record_connection_change(session, name, &connection, kind)?;
        Ok(connection)
    }

    pub fn remove_connection(&self, session: &Session, name: &str) -> Result<(), AccessError> {
        self.authorize(session, Action::ManageConnections, Resource::Engine)?;
        let mut state = self.lock_state();
        let connection = state
            .connections
            .get(name)
            .cloned()
            .ok_or_else(|| AccessError::UnknownConnection(name.to_string()))?;
        self.change_connections(&mut state, |connections| {
            connections.remove(name);
        })?;
        self.record_connection_change(
            session,
            name,
            &connection,
            SecurityEventKind::ConnectionRemoved,
        )
    }

    /// Every connection of the site, for whoever manages them.
    pub fn connections(
        &self,
        session: &Session,
    ) -> Result<BTreeMap<String, Connection>, AccessError> {
        self.authorize(session, Action::ManageConnections, Resource::Engine)?;
        Ok(self.lock_state().connections.connections.clone())
    }

    /// The connections this caller may use, asked once for each request that
    /// could use one. A connection that is not for the caller is left out and
    /// nothing is recorded, since the caller did not ask for it.
    pub fn usable_connections(
        &self,
        session: &Session,
    ) -> Result<BTreeMap<String, Connection>, AccessError> {
        let now = self.clock.now();
        let mut state = self.lock_state();
        self.live_session(&mut state, session, now)?;
        let state = &*state;
        let principal = state
            .principals
            .get(session.principal())
            .ok_or_else(|| AccessError::UnknownPrincipal(session.principal().to_string()))?;
        let mut usable = BTreeMap::new();
        for (name, connection) in &state.connections.connections {
            let outcome = self.engine.decide(
                &state.policies,
                principal,
                Action::UseConnection,
                &connection.to_entity(name, &state.principals),
                None,
                now,
            )?;
            match outcome {
                Outcome::Allowed { .. } => {
                    usable.insert(name.clone(), connection.clone());
                }
                Outcome::Denied { .. } => {}
                Outcome::Errored { errors, .. } => {
                    return Err(AccessError::Policy {
                        reason: errors.join("; "),
                    });
                }
            }
        }
        Ok(usable)
    }

    pub fn record_connection_use(
        &self,
        session: &Session,
        call: &ConnectionUse<'_>,
    ) -> Result<(), AccessError> {
        self.record(
            SecurityEvent::new(SecurityEventKind::ConnectionUsed, SOURCE)
                .field("principal", self.pseudonym(session.principal())?)
                .field("connection", call.connection)
                .field("tool", call.tool)
                .field("arguments_digest", call.arguments.to_string())
                .field("result_digest", call.result.to_string())
                .field("result_bytes", call.result_bytes.to_string())
                .field("took_ms", call.took.as_millis().to_string())
                .field("outcome", call.outcome),
        )
    }

    /// Takes `name` out of every connection's users, so that nobody given the
    /// same name later has what it was allowed, and puts `successor` in its
    /// place where there is one.
    pub(super) fn replace_connection_user(
        &self,
        state: &mut State,
        name: &str,
        successor: Option<&str>,
    ) -> Result<(), AccessError> {
        let is_named = |connection: &Connection| matches!(&connection.users, ConnectionUsers::Named(names) if names.contains(name));
        if !state.connections.connections.values().any(is_named) {
            return Ok(());
        }
        self.change_connections(state, |connections| {
            for connection in connections.values_mut() {
                if let ConnectionUsers::Named(names) = &mut connection.users
                    && names.remove(name)
                {
                    names.extend(successor.map(str::to_string));
                }
            }
        })
    }

    /// Applies `change` to a copy and writes the copy; the state in memory
    /// takes it only once the file holds it (specs/0144, LCF-1).
    fn change_connections(
        &self,
        state: &mut State,
        change: impl FnOnce(&mut BTreeMap<String, Connection>),
    ) -> Result<(), AccessError> {
        let mut changed = state.connections.clone();
        change(&mut changed.connections);
        let bytes = changed.to_bytes().map_err(AccessError::Serialize)?;
        self.store.write(store::CONNECTIONS_FILE, &bytes)?;
        state.connections = changed;
        Ok(())
    }

    /// The path is left out: the log holds no file name (CNX-13).
    fn record_connection_change(
        &self,
        actor: &Session,
        name: &str,
        connection: &Connection,
        kind: SecurityEventKind,
    ) -> Result<(), AccessError> {
        let event = SecurityEvent::new(kind, SOURCE)
            .field("principal", self.pseudonym(actor.principal())?)
            .field("connection", name)
            .field("kind", connection.source.kind());
        self.record(match &connection.users {
            ConnectionUsers::Everyone => event.field("users", "everyone"),
            ConnectionUsers::Named(names) => {
                let pseudonyms = names
                    .iter()
                    .map(|user| self.pseudonym(user))
                    .collect::<Result<Vec<_>, _>>()?;
                event.field("users", pseudonyms.join(" "))
            }
        })
    }
}
