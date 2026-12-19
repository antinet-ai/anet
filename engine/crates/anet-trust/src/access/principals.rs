//! Principal records (ACC-1 to ACC-5, ACC-8): who exists, what they may
//! log in with, which roles they hold and whether they are locked.

use super::roles::{PrincipalKind, ProgramPurpose, Role};
use crate::errors::AccessError;
use chrono::{DateTime, Duration, Utc};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

pub const MAX_PRINCIPAL_NAME_CHARS: usize = 64;
pub const MAX_FAILED_LOGINS: usize = 5;
pub const FAILED_LOGIN_WINDOW_MINUTES: i64 = 15;
pub const LOCK_MINUTES: i64 = 15;
const PRINCIPALS_FORMAT_VERSION: u32 = 1;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, tag = "credential", rename_all = "kebab-case")]
pub(crate) enum Credential {
    /// An Argon2id PHC string (ACC-6).
    Password { phc: String },
    /// The program's public keys in the key file form of `SignerPublicKeys`.
    Keys { keys_json: String },
    /// The owner of a personal site, who signs in only as the computer
    /// account that created the site, through its binding; nothing secret
    /// is stored, so nothing can be guessed or leaked (specs/0147, TWI-14).
    OperatingSystemAccount,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct PrincipalRecord {
    pub(crate) name: String,
    pub(crate) kind: PrincipalKind,
    pub(crate) purpose: Option<ProgramPurpose>,
    pub(crate) roles: BTreeSet<Role>,
    pub(crate) enabled: bool,
    pub(crate) credential: Credential,
    pub(crate) failed_logins: Vec<DateTime<Utc>>,
    pub(crate) locked_until: Option<DateTime<Utc>>,
}

impl PrincipalRecord {
    pub(crate) fn is_locked(&self, now: DateTime<Utc>) -> bool {
        self.locked_until.is_some_and(|until| now < until)
    }

    /// Notes a failed login and locks the principal when it is the fifth
    /// within the window (ACC-8). Returns whether the lock was just set.
    pub(crate) fn note_failed_login(&mut self, now: DateTime<Utc>) -> bool {
        let window_start = now - Duration::minutes(FAILED_LOGIN_WINDOW_MINUTES);
        self.failed_logins.retain(|at| *at >= window_start);
        self.failed_logins.push(now);
        if self.failed_logins.len() >= MAX_FAILED_LOGINS {
            self.failed_logins.clear();
            self.locked_until = Some(now + Duration::minutes(LOCK_MINUTES));
            return true;
        }
        false
    }

    pub(crate) fn has_failures(&self) -> bool {
        !self.failed_logins.is_empty() || self.locked_until.is_some()
    }

    pub(crate) fn clear_failures(&mut self) {
        self.failed_logins.clear();
        self.locked_until = None;
    }

    pub(crate) fn is_enabled_security_admin(&self) -> bool {
        self.enabled
            && self.kind == PrincipalKind::Person
            && self.roles.contains(&Role::SecurityAdmin)
    }

    /// The record as a listing shows it at `now`. A lock that has run out
    /// stays stored until the next login clears it; it is no lock any more
    /// and is not listed as one.
    pub(crate) fn summary(&self, now: DateTime<Utc>) -> PrincipalSummary {
        PrincipalSummary {
            name: self.name.clone(),
            kind: self.kind,
            purpose: self.purpose,
            roles: self.roles.clone(),
            enabled: self.enabled,
            locked_until: self.locked_until.filter(|until| now < *until),
        }
    }
}

/// What a SecurityAdmin sees when listing principals: everything but the
/// credential.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrincipalSummary {
    pub name: String,
    pub kind: PrincipalKind,
    pub purpose: Option<ProgramPurpose>,
    pub roles: BTreeSet<Role>,
    pub enabled: bool,
    pub locked_until: Option<DateTime<Utc>>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct PrincipalsFile {
    v: u32,
    principals: Vec<PrincipalRecord>,
}

#[derive(Clone, Default)]
pub(crate) struct PrincipalTable {
    by_name: BTreeMap<String, PrincipalRecord>,
    /// A number per principal, new for each principal created or loaded
    /// in this process, so state kept for a principal in memory (cached
    /// prompts) never passes to a later principal of the same name
    /// (specs/0077, EFM-4). Not written: nothing it guards outlives the
    /// process.
    incarnations: BTreeMap<String, u64>,
    next_incarnation: u64,
}

impl PrincipalTable {
    pub(crate) fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let file: PrincipalsFile =
            serde_json::from_slice(bytes).map_err(|error| error.to_string())?;
        if file.v != PRINCIPALS_FORMAT_VERSION {
            return Err(format!(
                "format version {} is not {PRINCIPALS_FORMAT_VERSION}",
                file.v
            ));
        }
        let mut by_name = BTreeMap::new();
        for record in file.principals {
            validate_name(&record.name).map_err(|error| error.to_string())?;
            if record.kind == PrincipalKind::Program && record.purpose.is_none() {
                return Err(format!("program {} has no purpose", record.name));
            }
            if by_name.insert(record.name.clone(), record).is_some() {
                return Err("a principal is listed twice".to_string());
            }
        }
        let mut table = Self {
            by_name: BTreeMap::new(),
            incarnations: BTreeMap::new(),
            next_incarnation: 0,
        };
        for (name, record) in by_name {
            table.number_new_incarnation(&name);
            table.by_name.insert(name, record);
        }
        Ok(table)
    }

    fn number_new_incarnation(&mut self, name: &str) {
        self.next_incarnation += 1;
        self.incarnations
            .insert(name.to_string(), self.next_incarnation);
    }

    /// This principal's number in this process (specs/0077, EFM-4).
    pub(crate) fn incarnation_of(&self, name: &str) -> Option<u64> {
        self.incarnations.get(name).copied()
    }

    pub(crate) fn to_bytes(&self) -> Result<Vec<u8>, serde_json::Error> {
        serde_json::to_vec_pretty(&PrincipalsFile {
            v: PRINCIPALS_FORMAT_VERSION,
            principals: self.by_name.values().cloned().collect(),
        })
    }

    pub(crate) fn get(&self, name: &str) -> Option<&PrincipalRecord> {
        self.by_name.get(name)
    }

    pub(crate) fn existing_mut(&mut self, name: &str) -> Result<&mut PrincipalRecord, AccessError> {
        self.by_name
            .get_mut(name)
            .ok_or_else(|| AccessError::UnknownPrincipal(name.to_string()))
    }

    pub(crate) fn insert_new(&mut self, record: PrincipalRecord) -> Result<(), AccessError> {
        if self.by_name.contains_key(&record.name) {
            return Err(AccessError::PrincipalExists(record.name));
        }
        self.number_new_incarnation(&record.name);
        self.by_name.insert(record.name.clone(), record);
        Ok(())
    }

    pub(crate) fn remove(&mut self, name: &str) -> Option<PrincipalRecord> {
        self.incarnations.remove(name);
        self.by_name.remove(name)
    }

    pub(crate) fn enabled_security_admins(&self) -> usize {
        self.by_name
            .values()
            .filter(|record| record.is_enabled_security_admin())
            .count()
    }

    pub(crate) fn summaries(&self, now: DateTime<Utc>) -> Vec<PrincipalSummary> {
        self.by_name
            .values()
            .map(|record| record.summary(now))
            .collect()
    }
}

/// A name is 1 to 64 characters with no control characters and no
/// whitespace at either end, so it reads the same wherever it is shown.
pub(crate) fn validate_name(name: &str) -> Result<(), AccessError> {
    let reason = if name.is_empty() {
        "it is empty"
    } else if name.chars().count() > MAX_PRINCIPAL_NAME_CHARS {
        "it is longer than 64 characters"
    } else if name.chars().any(char::is_control) {
        "it contains a control character"
    } else if name.trim() != name {
        "it starts or ends with whitespace"
    } else {
        return Ok(());
    };
    Err(AccessError::InvalidPrincipalName {
        name: name.to_string(),
        reason,
    })
}
