//! The requests the editors' port turned away, counted (specs/0172,
//! FIM-42): any page or account can send them without end, so they are
//! written to the security log as one record a minute at most.

use crate::caller_check::CallerRefusal;
use anet_trust::{SecurityEvent, SecurityEventKind, SecurityLog};
use std::sync::{Mutex, PoisonError};
use std::time::{Duration, Instant};

const SOURCE: &str = env!("CARGO_PKG_NAME");
const BETWEEN_RECORDS: Duration = Duration::from_secs(60);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TurnedAway {
    Caller(CallerRefusal),
    OtherAccount,
    /// The system does not say whose connection it is.
    UnknownAccount,
    TooManyConnections,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Counts {
    without_key: u64,
    foreign_host: u64,
    web_page: u64,
    other_account: u64,
    unknown_account: u64,
    too_many_connections: u64,
}

#[derive(Default)]
struct Counted {
    counts: Counts,
    last_recorded: Option<Instant>,
}

#[derive(Default)]
pub(crate) struct RefusedRequests(Mutex<Counted>);

impl RefusedRequests {
    pub(crate) fn note(&self, turned_away: TurnedAway) {
        let mut counted = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        let count = match turned_away {
            TurnedAway::Caller(CallerRefusal::NoKey) => &mut counted.counts.without_key,
            TurnedAway::Caller(CallerRefusal::ForeignHost) => &mut counted.counts.foreign_host,
            TurnedAway::Caller(CallerRefusal::WebPage) => &mut counted.counts.web_page,
            TurnedAway::OtherAccount => &mut counted.counts.other_account,
            TurnedAway::UnknownAccount => &mut counted.counts.unknown_account,
            TurnedAway::TooManyConnections => &mut counted.counts.too_many_connections,
        };
        *count = count.saturating_add(1);
    }

    /// Records what was counted, unless the last record is less than a
    /// minute old.
    pub(crate) fn record_if_due(&self, log: &SecurityLog, now: Instant) {
        self.record(log, now, BETWEEN_RECORDS);
    }

    /// Records what is left when the service stops.
    pub(crate) fn record_rest(&self, log: &SecurityLog) {
        self.record(log, Instant::now(), Duration::ZERO);
    }

    fn record(&self, log: &SecurityLog, now: Instant, apart: Duration) {
        let Some(counts) = self.take(now, apart) else {
            return;
        };
        let event = SecurityEvent::new(SecurityEventKind::EditorRequestsRefused, SOURCE)
            .field("without_key", counts.without_key)
            .field("foreign_host", counts.foreign_host)
            .field("web_page", counts.web_page)
            .field("other_account", counts.other_account)
            .field("unknown_account", counts.unknown_account)
            .field("too_many_connections", counts.too_many_connections);
        if let Err(error) = log.record(event) {
            tracing::error!(%error, ?counts, "could not record the refused requests of the editors' address");
        }
    }

    fn take(&self, now: Instant, apart: Duration) -> Option<Counts> {
        let mut counted = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        let too_soon = counted
            .last_recorded
            .is_some_and(|last| now.saturating_duration_since(last) < apart);
        if too_soon || counted.counts == Counts::default() {
            return None;
        }
        counted.last_recorded = Some(now);
        Some(std::mem::take(&mut counted.counts))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_flood_is_one_record_a_minute_and_loses_no_count() {
        let refused = RefusedRequests::default();
        let start = Instant::now();
        assert_eq!(refused.take(start, BETWEEN_RECORDS), None);
        let mut taken = Vec::new();
        for second in 0..150 {
            for _ in 0..10 {
                refused.note(TurnedAway::Caller(CallerRefusal::NoKey));
            }
            taken.extend(refused.take(start + Duration::from_secs(second), BETWEEN_RECORDS));
        }
        let counts: Vec<u64> = taken.iter().map(|counts| counts.without_key).collect();
        assert_eq!(counts, [10, 600, 600]);
        let rest = refused.take(start + Duration::from_secs(150), Duration::ZERO);
        assert_eq!(rest.unwrap().without_key, 290);
    }

    #[test]
    fn each_reason_has_its_own_count() {
        let refused = RefusedRequests::default();
        for turned_away in [
            TurnedAway::Caller(CallerRefusal::ForeignHost),
            TurnedAway::Caller(CallerRefusal::WebPage),
            TurnedAway::Caller(CallerRefusal::WebPage),
            TurnedAway::OtherAccount,
            TurnedAway::UnknownAccount,
            TurnedAway::TooManyConnections,
        ] {
            refused.note(turned_away);
        }
        assert_eq!(
            refused.take(Instant::now(), BETWEEN_RECORDS),
            Some(Counts {
                without_key: 0,
                foreign_host: 1,
                web_page: 2,
                other_account: 1,
                unknown_account: 1,
                too_many_connections: 1,
            })
        );
    }
}
