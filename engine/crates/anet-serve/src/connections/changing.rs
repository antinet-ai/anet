//! The part of the site's connections that concerns changes: which may change, and the calls
//! that read them or prepare a change (specs/0170, CNX-13; specs/0177, CHG-2, CHG-7).

use super::{ConnectionProblem, Connections, ReadFailure, THE_CONVERSATION};
use crate::answer_drafts::AnswerDrafts;
use crate::changeable_places::{check_changeable, touches_program};
use crate::errors::ServeError;
use anet_connections::{
    CallError, CallLimits, CallResult, ConversationTables, HelperProgram, QUERY_TABLE_TOOL,
};
use anet_trust::{ConnectedProgram, ConnectionSource, ConnectionUse, Session, Sha256Digest};
use serde_json::Value;
use std::time::{Duration, Instant};

impl Connections {
    pub(super) fn check_may_change(
        &self,
        session: &Session,
        source: &ConnectionSource,
    ) -> Result<(), ServeError> {
        let ConnectionSource::Folder { path } = source else {
            return Err(ConnectionProblem::OnlyFoldersChange.into());
        };
        let programs: Vec<ConnectedProgram> = self
            .access
            .connections(session)?
            .into_values()
            .filter_map(|connection| match connection.source {
                ConnectionSource::Program(program) => Some(program),
                ConnectionSource::Folder { .. } | ConnectionSource::Database { .. } => None,
            })
            .collect();
        Ok(check_changeable(path, &programs)?)
    }

    /// Refuses a program whose files an answer could prepare changes to.
    pub(super) fn check_starts_from_nothing_changeable(
        &self,
        session: &Session,
        command: &[String],
    ) -> Result<(), ServeError> {
        for connection in self.access.connections(session)?.values() {
            if connection.may_change
                && let Some(place) = connection.source.place()
                && touches_program(place, command)
                    .map_err(|error| ConnectionProblem::CannotOpen(error.kind()))?
            {
                return Err(ConnectionProblem::StartsFromChangeable.into());
            }
        }
        Ok(())
    }

    /// Whether a connection this caller may use may change (specs/0177,
    /// CHG-31).
    pub(crate) fn may_change_for(&self, session: &Session) -> Result<bool, ServeError> {
        Ok(self
            .access
            .usable_connections(session)?
            .values()
            .any(|connection| connection.may_change))
    }

    /// Runs one call and records it (CNX-13). Whether the caller may use the
    /// connection, and whether it still is what was connected, is asked anew
    /// for every call, since an answer can outlast either. Where the caller's
    /// answers may prepare changes to it, the call sees those of this answer
    /// and adds to them. The outer error is the engine's own.
    pub(crate) fn read(
        &self,
        session: &Session,
        name: &str,
        (tool, arguments): (&str, &Value),
        limits: &CallLimits,
        drafts: &mut AnswerDrafts,
    ) -> Result<Result<CallResult, ReadFailure>, ServeError> {
        let started = Instant::now();
        let connection = self.access.usable_connections(session)?.remove(name);
        let may_change = match &connection {
            Some(connection) => self.changes.may_prepare(session, name, connection)?,
            None => false,
        };
        let asked_of = connection
            .as_ref()
            .map(|connection| connection.source.clone());
        let mut read = match connection {
            None => Err(ReadFailure::Gone),
            Some(connection) => match self.problem_of(&connection.source) {
                Some(problem) => Err(ReadFailure::Problem(problem)),
                None if self.is_half_changed(&connection.source)? => {
                    Err(ReadFailure::Problem(ConnectionProblem::HalfChanged))
                }
                None if !self
                    .offered_tools(&connection.source, may_change)
                    .iter()
                    .any(|offered| offered.name == tool) =>
                {
                    Err(ReadFailure::Call(CallError::UnknownTool))
                }
                None => {
                    let reader = self.reader_of_connection(name, &connection.source);
                    // Asked once the program is among those that a removal ends.
                    if !self.access.is_connected_to(&connection.source) {
                        Err(ReadFailure::Gone)
                    } else if let Some(place) = connection.source.place().filter(|_| may_change) {
                        let starts_a_change =
                            drafts.prepares(name, tool) && !drafts.holds_changes_to(name);
                        match self.changes.too_many_waiting(session)? {
                            Some(waiting) if starts_a_change => {
                                Err(ReadFailure::TooManyWaiting(waiting))
                            }
                            _ => drafts.call(name, place, &reader, (tool, arguments), limits),
                        }
                    } else {
                        reader
                            .call(tool, arguments, limits)
                            .map_err(ReadFailure::Call)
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
        self.record(session, name, (tool, arguments), &read, started.elapsed())?;
        if let Some(source) = asked_of.filter(|source| self.access.is_connected_to(source)) {
            self.look_at_documents_after_a_call(name, &source)?;
        }
        Ok(read)
    }

    fn record(
        &self,
        session: &Session,
        name: &str,
        (tool, arguments): (&str, &Value),
        read: &Result<CallResult, ReadFailure>,
        took: Duration,
    ) -> Result<(), ServeError> {
        let (result, result_bytes, outcome) = match read {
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
                took,
                outcome,
            },
        )?;
        Ok(())
    }

    /// The program that reads a database, or tables of a conversation, in a
    /// process of its own.
    pub(crate) fn reader(&self) -> HelperProgram {
        self.database_reader.clone()
    }

    /// Runs one query over the tables of the caller's own conversation and
    /// records it as a call to a connection is (specs/0186, TQA-11).
    pub(crate) fn query_tables(
        &self,
        session: &Session,
        tables: &ConversationTables,
        arguments: &Value,
        limits: &CallLimits,
    ) -> Result<Result<CallResult, ReadFailure>, ServeError> {
        let started = Instant::now();
        let read = tables.call(arguments, limits).map_err(ReadFailure::Call);
        self.record(
            session,
            THE_CONVERSATION,
            (QUERY_TABLE_TOOL, arguments),
            &read,
            started.elapsed(),
        )?;
        Ok(read)
    }

    fn is_half_changed(&self, source: &ConnectionSource) -> Result<bool, ServeError> {
        match source.place() {
            Some(place) => Ok(!self.changes.is_settled_at(place)?),
            None => Ok(false),
        }
    }
}
