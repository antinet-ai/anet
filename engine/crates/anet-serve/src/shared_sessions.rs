//! One session for the connections of one account on a local port
//! (specs/0172, FIM-42, FIM-43). Apps and editors open a connection for
//! each request, and a session of its own for each would write two records
//! to the security log for every keystroke that is given up.

use crate::errors::ServeError;
use crate::peer::{ConnectionInfo, Entry};
use anet_trust::errors::AccessError;
use anet_trust::{AccessControl, PeerAccount, Session};
use std::collections::HashSet;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

/// How long a session outlives the last connection that used it (FIM-43).
const KEPT_AFTER_THE_LAST_CONNECTION: Duration = Duration::from_secs(60);

struct SharedSession {
    entry: Entry,
    account: PeerAccount,
    session: Session,
    /// The open connections that have used it. An editor's are not counted:
    /// its session lasts until the port is closed (FIM-42).
    connections: HashSet<u64>,
    unused_since: Option<Instant>,
}

pub(crate) struct SharedSessions {
    access: Arc<AccessControl>,
    held: Mutex<Vec<SharedSession>>,
}

impl SharedSessions {
    pub(crate) fn new(access: Arc<AccessControl>) -> Self {
        Self {
            access,
            held: Mutex::new(Vec::new()),
        }
    }

    fn lock(&self) -> MutexGuard<'_, Vec<SharedSession>> {
        self.held.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The session `principal` has on the connection's port, opened with
    /// `log_in` when there is none or the access layer has ended it. The
    /// lock is held meanwhile, so requests that arrive together open one.
    pub(crate) fn session_for(
        &self,
        connection: &ConnectionInfo,
        principal: &str,
        log_in: impl FnOnce() -> Result<Session, AccessError>,
    ) -> Result<Session, ServeError> {
        let mut held = self.lock();
        let position = held.iter().position(|shared| {
            shared.entry == connection.entry && shared.account == connection.peer.account
        });
        let open = match position {
            Some(position) => self.is_open_for(&held[position].session, principal)?,
            None => false,
        };
        let position = match position {
            Some(position) if open => position,
            Some(position) => {
                held[position].session = log_in()?;
                position
            }
            None => {
                held.push(SharedSession {
                    entry: connection.entry,
                    account: connection.peer.account.clone(),
                    session: log_in()?,
                    connections: HashSet::new(),
                    unused_since: None,
                });
                held.len() - 1
            }
        };
        let shared = &mut held[position];
        if connection.entry == Entry::LocalPort {
            shared.connections.insert(connection.id);
            shared.unused_since = None;
        }
        Ok(shared.session.clone())
    }

    /// A session of another principal is ended here: the account's binding
    /// has changed since it was opened.
    fn is_open_for(&self, session: &Session, principal: &str) -> Result<bool, ServeError> {
        match self.access.check_session(session) {
            Ok(()) if session.principal() == principal => Ok(true),
            Ok(()) => {
                self.log_out(session)?;
                Ok(false)
            }
            Err(AccessError::SessionEnded) => Ok(false),
            Err(error) => Err(error.into()),
        }
    }

    fn log_out(&self, session: &Session) -> Result<(), ServeError> {
        match self.access.logout(session) {
            // A session the access layer already ended is already gone.
            Ok(()) | Err(AccessError::SessionEnded | AccessError::UnknownSession(_)) => Ok(()),
            Err(error) => Err(error.into()),
        }
    }

    pub(crate) fn connection_closed(&self, connection_id: u64, now: Instant) {
        for shared in self.lock().iter_mut() {
            if shared.connections.remove(&connection_id) && shared.connections.is_empty() {
                shared.unused_since = Some(now);
            }
        }
    }

    pub(crate) fn end_unused(&self, now: Instant) -> Result<(), ServeError> {
        self.end_where(|shared| {
            shared.unused_since.is_some_and(|since| {
                now.saturating_duration_since(since) >= KEPT_AFTER_THE_LAST_CONNECTION
            })
        })
    }

    pub(crate) fn end_entry(&self, entry: Entry) -> Result<(), ServeError> {
        self.end_where(|shared| shared.entry == entry)
    }

    pub(crate) fn end_all(&self) -> Result<(), ServeError> {
        self.end_where(|_| true)
    }

    /// Ends every session `chosen` names, and reports the first failure once
    /// all of them have been tried.
    fn end_where(&self, chosen: impl Fn(&SharedSession) -> bool) -> Result<(), ServeError> {
        let mut held = self.lock();
        let (ending, kept) = held.drain(..).partition(|shared| chosen(shared));
        *held = kept;
        drop(held);
        let ending: Vec<SharedSession> = ending;
        let mut first_failure = Ok(());
        for shared in &ending {
            let outcome = self.log_out(&shared.session);
            first_failure = first_failure.and(outcome);
        }
        first_failure
    }
}

#[cfg(test)]
#[path = "shared_sessions_tests.rs"]
mod tests;
