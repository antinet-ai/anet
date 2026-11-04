//! Sessions and their limits (ACC-13, ACC-14).

use super::roles::PrincipalKind;
use crate::digest::{decode_hex, encode_hex};
use crate::errors::AccessError;
use aws_lc_rs::rand::{SecureRandom, SystemRandom};
use chrono::{DateTime, Duration, Utc};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

const SESSION_ID_BYTES: usize = 16;

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SessionId([u8; SESSION_ID_BYTES]);

impl SessionId {
    fn generate() -> Result<Self, AccessError> {
        let mut bytes = [0u8; SESSION_ID_BYTES];
        SystemRandom::new()
            .fill(&mut bytes)
            .map_err(|_| AccessError::Random)?;
        Ok(Self(bytes))
    }

    pub fn from_hex(text: &str) -> Result<Self, AccessError> {
        let mut bytes = [0u8; SESSION_ID_BYTES];
        decode_hex(text, &mut bytes)
            .ok_or_else(|| AccessError::InvalidSessionId(text.to_string()))?;
        Ok(Self(bytes))
    }
}

impl fmt::Display for SessionId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&encode_hex(&self.0))
    }
}

impl fmt::Debug for SessionId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "SessionId({self})")
    }
}

struct SessionHandle {
    id: SessionId,
    principal: String,
    kind: PrincipalKind,
}

/// The handle a login returns. It names the principal; whether it is still
/// open is decided at every use from the session table (ACC-13).
#[derive(Clone)]
pub struct Session(Arc<SessionHandle>);

impl Session {
    pub fn id(&self) -> SessionId {
        self.0.id
    }

    pub fn principal(&self) -> &str {
        &self.0.principal
    }

    pub fn kind(&self) -> PrincipalKind {
        self.0.kind
    }
}

impl fmt::Debug for Session {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Session")
            .field("id", &self.0.id)
            .field("principal", &self.0.principal)
            .field("kind", &self.0.kind)
            .finish()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SessionEndReason {
    Idle,
    Lifetime,
    PrincipalDisabled,
    PrincipalRemoved,
    PrincipalLocked,
    LoggedOut,
    EndedByAdmin,
    Displaced,
}

impl SessionEndReason {
    pub fn name(self) -> &'static str {
        match self {
            SessionEndReason::Idle => "idle",
            SessionEndReason::Lifetime => "lifetime",
            SessionEndReason::PrincipalDisabled => "principal_disabled",
            SessionEndReason::PrincipalRemoved => "principal_removed",
            SessionEndReason::PrincipalLocked => "principal_locked",
            SessionEndReason::LoggedOut => "logged_out",
            SessionEndReason::EndedByAdmin => "ended_by_admin",
            SessionEndReason::Displaced => "displaced",
        }
    }
}

/// The site's session limits, changed by a ConfigureAdmin (ACC-13,
/// ACC-14). Zero idle minutes means no idle limit.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Settings {
    pub person_idle_minutes: u32,
    pub person_lifetime_hours: u32,
    pub program_idle_minutes: u32,
    pub program_lifetime_hours: u32,
    pub max_person_sessions: u32,
}

impl Settings {
    pub const MAX_IDLE_MINUTES: u32 = 60;
    pub const MAX_LIFETIME_HOURS: u32 = 24;
    pub const MAX_PERSON_SESSIONS: u32 = 10;

    pub fn validate(&self) -> Result<(), AccessError> {
        let reason = if self.person_idle_minutes == 0 {
            "a person's idle limit must be at least one minute"
        } else if self.person_idle_minutes > Self::MAX_IDLE_MINUTES
            || self.program_idle_minutes > Self::MAX_IDLE_MINUTES
        {
            "an idle limit must be at most 60 minutes"
        } else if self.person_lifetime_hours == 0 || self.program_lifetime_hours == 0 {
            "a session lifetime must be at least one hour"
        } else if self.person_lifetime_hours > Self::MAX_LIFETIME_HOURS
            || self.program_lifetime_hours > Self::MAX_LIFETIME_HOURS
        {
            "a session lifetime must be at most 24 hours"
        } else if self.max_person_sessions == 0 {
            "a person must be allowed at least one session"
        } else if self.max_person_sessions > Self::MAX_PERSON_SESSIONS {
            "a person may be allowed at most 10 sessions"
        } else {
            return Ok(());
        };
        Err(AccessError::Settings { reason })
    }

    fn idle_limit(&self, kind: PrincipalKind) -> Option<Duration> {
        let minutes = match kind {
            PrincipalKind::Person => self.person_idle_minutes,
            PrincipalKind::Program => self.program_idle_minutes,
        };
        (minutes > 0).then(|| Duration::minutes(i64::from(minutes)))
    }

    fn lifetime(&self, kind: PrincipalKind) -> Duration {
        let hours = match kind {
            PrincipalKind::Person => self.person_lifetime_hours,
            PrincipalKind::Program => self.program_lifetime_hours,
        };
        Duration::hours(i64::from(hours))
    }
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            person_idle_minutes: 15,
            person_lifetime_hours: 12,
            program_idle_minutes: 0,
            program_lifetime_hours: 24,
            max_person_sessions: 2,
        }
    }
}

struct OpenSession {
    session: Session,
    /// Position in the order sessions were opened, which decides
    /// displacement (ACC-14) even when two open in the same instant.
    opened: u64,
    created: DateTime<Utc>,
    last_used: DateTime<Utc>,
}

#[derive(Default)]
pub(crate) struct SessionTable {
    open: BTreeMap<SessionId, OpenSession>,
    next_opened: u64,
}

impl SessionTable {
    pub(crate) fn open(
        &mut self,
        principal: &str,
        kind: PrincipalKind,
        now: DateTime<Utc>,
    ) -> Result<Session, AccessError> {
        let session = Session(Arc::new(SessionHandle {
            id: SessionId::generate()?,
            principal: principal.to_string(),
            kind,
        }));
        let opened = self.next_opened;
        self.next_opened += 1;
        self.open.insert(
            session.id(),
            OpenSession {
                session: session.clone(),
                opened,
                created: now,
                last_used: now,
            },
        );
        Ok(session)
    }

    /// Whether the session is still open under the limits, marking it used
    /// now if so; otherwise why it is over, after removing it.
    pub(crate) fn touch(
        &mut self,
        id: SessionId,
        settings: &Settings,
        now: DateTime<Utc>,
    ) -> Result<Session, Option<SessionEndReason>> {
        let Some(open) = self.open.get_mut(&id) else {
            return Err(None);
        };
        let kind = open.session.kind();
        let over = if now.signed_duration_since(open.created) > settings.lifetime(kind) {
            Some(SessionEndReason::Lifetime)
        } else if settings
            .idle_limit(kind)
            .is_some_and(|limit| now.signed_duration_since(open.last_used) > limit)
        {
            Some(SessionEndReason::Idle)
        } else {
            None
        };
        match over {
            Some(reason) => {
                self.open.remove(&id);
                Err(Some(reason))
            }
            None => {
                open.last_used = now;
                Ok(open.session.clone())
            }
        }
    }

    pub(crate) fn remove(&mut self, id: SessionId) -> Option<Session> {
        self.open.remove(&id).map(|open| open.session)
    }

    pub(crate) fn get(&self, id: SessionId) -> Option<&Session> {
        self.open.get(&id).map(|open| &open.session)
    }

    pub(crate) fn of_principal(&self, principal: &str) -> Vec<SessionId> {
        self.open
            .values()
            .filter(|open| open.session.principal() == principal)
            .map(|open| open.session.id())
            .collect()
    }

    /// The oldest open session of a principal, for displacement (ACC-14).
    pub(crate) fn oldest_of_principal(&self, principal: &str) -> Option<SessionId> {
        self.open
            .values()
            .filter(|open| open.session.principal() == principal)
            .min_by_key(|open| open.opened)
            .map(|open| open.session.id())
    }

    pub(crate) fn count_of_principal(&self, principal: &str) -> usize {
        self.open
            .values()
            .filter(|open| open.session.principal() == principal)
            .count()
    }
}
