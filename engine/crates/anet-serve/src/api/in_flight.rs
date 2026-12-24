//! The requests answered now, and the site's limit on them (specs/0015,
//! SRV-11).

use crate::errors::ServeError;
use crate::peer::ConnectionInfo;
use anet_trust::{Session, SessionId};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};

/// What the limit is counted for: the session, or the connection where
/// several share a session (specs/0172, FIM-43). Completions are counted
/// for the session everywhere: an editor opens a connection for each, so a
/// count for the connection would bound nothing (FIM-26).
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum CountedFor {
    Session(SessionId),
    Connection(u64),
}

/// Completions are counted apart, since an editor asks for several while a
/// person types (specs/0172, FIM-26).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum RequestKind {
    TextCompletion,
    Other,
}

type Counted = (CountedFor, RequestKind);

#[derive(Clone, Default)]
pub(super) struct InFlight(Arc<Mutex<HashMap<Counted, u32>>>);

impl InFlight {
    /// One more request, or the refusal of one over `limit`.
    pub(super) fn take_slot(
        &self,
        connection: &ConnectionInfo,
        session: &Session,
        kind: RequestKind,
        limit: u32,
    ) -> Result<InFlightSlot, ServeError> {
        let counted_for = if connection.shares_session() && kind != RequestKind::TextCompletion {
            CountedFor::Connection(connection.id)
        } else {
            CountedFor::Session(session.id())
        };
        let counted = (counted_for, kind);
        let mut table = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        let count = table.entry(counted).or_insert(0);
        if *count >= limit {
            return Err(ServeError::TooManyInFlight(limit));
        }
        *count += 1;
        Ok(InFlightSlot {
            in_flight: self.clone(),
            counted,
        })
    }
}

/// Held until the request has been answered.
pub(super) struct InFlightSlot {
    in_flight: InFlight,
    counted: Counted,
}

impl Drop for InFlightSlot {
    fn drop(&mut self) {
        let mut table = self
            .in_flight
            .0
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(count) = table.get_mut(&self.counted) {
            *count = count.saturating_sub(1);
            if *count == 0 {
                table.remove(&self.counted);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::peer::Entry;
    use anet_test_support::{AccessFixture, private_directory, private_temp_dir};
    use anet_trust::{PeerIdentity, SecurityLog, SecurityLogConfig, SiteKey};

    fn connection(id: u64, entry: Entry) -> ConnectionInfo {
        ConnectionInfo {
            id,
            peer: PeerIdentity {
                account: anet_test_support::current_peer_account(),
                pid: None,
                network_address: None,
            },
            entry,
        }
    }

    #[test]
    fn a_shared_session_is_limited_by_connection_and_any_other_by_session() {
        let workspace = private_temp_dir();
        let [access, log_directory] = ["access", "log"].map(|name| workspace.path().join(name));
        private_directory(&access);
        private_directory(&log_directory);
        let (log, _) = SecurityLog::create(SecurityLogConfig::new(&log_directory)).unwrap();
        let fixture = AccessFixture::create(&access, log, SiteKey::from_bytes([7; 32]));
        let session = &fixture.product;

        for (entry, taken_by_the_second) in [
            (Entry::LocalPort, 2),
            (Entry::EditorPort, 2),
            (Entry::OwnSocket, 0),
            (Entry::Network, 0),
        ] {
            let in_flight = InFlight::default();
            let (first, second) = (connection(1, entry), connection(2, entry));
            let held: Vec<InFlightSlot> = (0..2)
                .map(|_| {
                    in_flight
                        .take_slot(&first, session, RequestKind::Other, 2)
                        .unwrap()
                })
                .collect();
            assert!(matches!(
                in_flight.take_slot(&first, session, RequestKind::Other, 2),
                Err(ServeError::TooManyInFlight(2))
            ));
            let others: Vec<InFlightSlot> = (0..3)
                .map_while(|_| {
                    in_flight
                        .take_slot(&second, session, RequestKind::Other, 2)
                        .ok()
                })
                .collect();
            assert_eq!(others.len(), taken_by_the_second, "{entry:?}");
            let completions: Vec<InFlightSlot> = (0..9)
                .map_while(|_| {
                    in_flight
                        .take_slot(&first, session, RequestKind::TextCompletion, 8)
                        .ok()
                })
                .collect();
            assert_eq!(completions.len(), 8, "{entry:?}");
            assert!(
                in_flight
                    .take_slot(&second, session, RequestKind::TextCompletion, 8)
                    .is_err(),
                "{entry:?}"
            );
            drop((held, others, completions));
            assert!(in_flight.0.lock().unwrap().is_empty());
        }
    }
}
