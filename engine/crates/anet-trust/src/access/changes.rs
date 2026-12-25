//! Who may decide on a change an answer prepared, and what the log keeps of it (specs/0177,
//! CHG-18, CHG-28, CHG-30).

use super::actions::{Action, Resource, ResourceEntity};
use super::connections::Connection;
use super::policy::Outcome;
use super::principals::PrincipalRecord;
use super::roles::PrincipalKind;
use super::sessions::Session;
use super::{AccessControl, SOURCE, State};
use crate::Sha256Digest;
use crate::errors::AccessError;
use crate::security_log::{SecurityEvent, SecurityEventKind};
use std::path::Path;

/// What a person needs on a connection to decide on a change to it.
const TO_CHANGE: [Action; 2] = [Action::UseConnection, Action::ApproveChange];

/// One change as the log keeps it: no path, no file or table, no contents.
#[derive(Clone, Copy, Debug)]
pub struct LoggedChange<'change> {
    /// The pseudonym of the person whose answer prepared it.
    pub person: &'change str,
    pub connection: &'change str,
    pub number: u64,
    pub digest: Sha256Digest,
    /// Files or rows.
    pub count: usize,
}

impl AccessControl {
    pub fn record_connection_change_of(
        &self,
        kind: SecurityEventKind,
        change: &LoggedChange<'_>,
    ) -> Result<(), AccessError> {
        self.record(
            SecurityEvent::new(kind, SOURCE)
                .field("principal", change.person)
                .field("connection", change.connection)
                .field("change", change.number.to_string())
                .field("change_digest", change.digest.to_string())
                .field("count", change.count.to_string()),
        )
    }

    /// Whether the person with this pseudonym could still say yes to a change
    /// to `place` through this connection, for the engine's own housekeeping.
    pub fn is_open_to_changes_of(
        &self,
        person: &str,
        connection: &str,
        place: &Path,
    ) -> Result<bool, AccessError> {
        let state = self.lock_state();
        let Some(connected) =
            connection_to(&state, connection, place).filter(|connected| connected.may_change)
        else {
            return Ok(false);
        };
        for summary in state.principals.summaries(self.clock.now()) {
            if summary.kind != PrincipalKind::Person || self.pseudonym(&summary.name)? != person {
                continue;
            }
            let Some(principal) = state.principals.get(&summary.name) else {
                return Ok(false);
            };
            let resource = connected.to_entity(connection, &state.principals);
            return self.are_allowed(&state, principal, &TO_CHANGE, &resource);
        }
        Ok(false)
    }

    /// Whether this caller could decide on a change to `place` that was
    /// prepared through this connection. Nothing is recorded, since the caller
    /// did not ask for it.
    pub fn may_decide_on_change(
        &self,
        session: &Session,
        connection: &str,
        place: &Path,
    ) -> Result<bool, AccessError> {
        let now = self.clock.now();
        let mut state = self.lock_state();
        self.live_session(&mut state, session, now)?;
        let principal = state
            .principals
            .get(session.principal())
            .ok_or_else(|| AccessError::UnknownPrincipal(session.principal().to_string()))?;
        match connection_to(&state, connection, place) {
            Some(connected) => {
                let resource = connected.to_entity(connection, &state.principals);
                self.are_allowed(&state, principal, &TO_CHANGE, &resource)
            }
            None => {
                let manages = [Action::ManageConnections];
                self.are_allowed(&state, principal, &manages, &ResourceEntity::Engine)
            }
        }
    }

    fn are_allowed(
        &self,
        state: &State,
        principal: &PrincipalRecord,
        actions: &[Action],
        resource: &ResourceEntity,
    ) -> Result<bool, AccessError> {
        for &action in actions {
            let now = self.clock.now();
            let outcome =
                self.engine
                    .decide(&state.policies, principal, action, resource, None, now)?;
            if !matches!(outcome, Outcome::Allowed { .. }) {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// As [`Self::may_decide_on_change`], for a caller who asked. Where the
    /// connection is gone or leads elsewhere now, its changes can be taken
    /// back by who may manage connections (CHG-30).
    pub fn authorize_change(
        &self,
        session: &Session,
        connection: &str,
        place: &Path,
    ) -> Result<(), AccessError> {
        let is_connected = connection_to(&self.lock_state(), connection, place).is_some();
        if is_connected {
            for action in TO_CHANGE {
                self.authorize(session, action, Resource::Connection(connection))?;
            }
        } else {
            self.authorize(session, Action::ManageConnections, Resource::Engine)?;
        }
        Ok(())
    }

    /// Whether the site still has a person with this pseudonym.
    pub fn has_person(&self, pseudonym: &str) -> Result<bool, AccessError> {
        let people = self.lock_state().principals.summaries(self.clock.now());
        for person in people {
            if person.kind == PrincipalKind::Person && self.pseudonym(&person.name)? == pseudonym {
                return Ok(true);
            }
        }
        Ok(false)
    }
}

fn connection_to<'state>(
    state: &'state State,
    name: &str,
    place: &Path,
) -> Option<&'state Connection> {
    state
        .connections
        .get(name)
        .filter(|connection| connection.source.place() == Some(place))
}
