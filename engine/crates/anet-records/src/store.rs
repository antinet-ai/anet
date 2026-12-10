//! The record stream: a security log of its own plus the day key file
//! (REC-1 to REC-9).

use crate::decision_index::{DecisionIndex, DecisionStanding, LineStage, Stage};
use crate::errors::RecordsError;
use crate::keys::{DayKey, SiteKey, key_file_key};
use crate::records::{
    ActionInput, ActionRecord, BoardReplyRecord, DecisionId, DecisionInput, DecisionRecord,
    ExplanationRecord, OperatorAction, OperatorPseudonym, ReadRecord,
};
use crate::sealing::{open, seal};
use anet_trust::security_log::InitialKey;
use anet_trust::{
    AccessControl, Action, Resource, SecurityEvent, SecurityEventKind, SecurityLog,
    SecurityLogConfig, Session,
};
use chrono::{DateTime, NaiveDate, Utc};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};

const SOURCE: &str = "anet-records";
const KEY_FILE_NAME: &str = "day-keys.json";
const KEY_FILE_VERSION: u32 = 1;
pub(crate) const DECISION_EVENT: &str = "decision_recorded";
pub(crate) const ACTION_EVENT: &str = "operator_action_recorded";
const EXPLANATION_EVENT: &str = "explanation_recorded";
const BOARD_REPLY_EVENT: &str = "board_reply_recorded";

/// One decision in this many is held out of training (REC-7).
pub const HELD_OUT_ONE_IN: u8 = 10;

#[derive(Clone, Serialize, Deserialize)]
struct KeyFile {
    v: u32,
    /// Day to the day key sealed under the key-file key with the day as
    /// associated data.
    days: BTreeMap<NaiveDate, String>,
    /// The days whose key was removed, each with whether its
    /// `records_shredded` event is in the stream (specs/0120, LCS-12). A
    /// file written before that spec has none.
    #[serde(default)]
    shredded: BTreeMap<NaiveDate, ShredNote>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum ShredNote {
    /// The key is gone and the event is still to be recorded: the process
    /// stopped, or the stream refused, between the two.
    Owed,
    Recorded,
}

/// Where one day of records stands. The key file is the only place this is
/// kept, and a day is in exactly one of these.
enum DayState<'key_file> {
    /// No record was ever sealed for the day.
    NeverKeyed,
    Keyed(&'key_file str),
    Shredded(ShredNote),
}

impl KeyFile {
    fn state_of(&self, day: NaiveDate) -> DayState<'_> {
        if let Some(note) = self.shredded.get(&day) {
            return DayState::Shredded(*note);
        }
        match self.days.get(&day) {
            Some(sealed) => DayState::Keyed(sealed),
            None => DayState::NeverKeyed,
        }
    }
}

pub struct DecisionRecords {
    directory: PathBuf,
    log: Arc<SecurityLog>,
    access: Arc<AccessControl>,
    site_key: SiteKey,
    retention_days: u32,
    key_file: Mutex<KeyFile>,
    /// Taken before `key_file` by everything that writes to the stream,
    /// so the index reads the stream only while nothing is written to it.
    index: Mutex<DecisionIndex>,
}

impl std::fmt::Debug for DecisionRecords {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("DecisionRecords")
            .field("directory", &self.directory)
            .field("retention_days", &self.retention_days)
            .finish_non_exhaustive()
    }
}

impl DecisionRecords {
    /// Creates the stream in an existing private directory and returns the
    /// log's initial key once, for the auditor (REC-9). Reading and
    /// shredding are checked against `access` (specs/0014, ACC-23).
    pub fn create(
        directory: &Path,
        site_key: SiteKey,
        retention_days: u32,
        access: Arc<AccessControl>,
    ) -> Result<(Self, InitialKey), RecordsError> {
        let (log, initial_key) = SecurityLog::create(SecurityLogConfig::new(directory))?;
        let key_file = KeyFile {
            v: KEY_FILE_VERSION,
            days: BTreeMap::new(),
            shredded: BTreeMap::new(),
        };
        write_key_file(directory, &key_file)?;
        let index = DecisionIndex::open(&log)?;
        Ok((
            Self {
                directory: directory.to_path_buf(),
                log,
                access,
                site_key,
                retention_days,
                key_file: Mutex::new(key_file),
                index: Mutex::new(index),
            },
            initial_key,
        ))
    }

    pub fn open(
        directory: &Path,
        site_key: SiteKey,
        retention_days: u32,
        access: Arc<AccessControl>,
    ) -> Result<Self, RecordsError> {
        let log = SecurityLog::open(SecurityLogConfig::new(directory))?;
        let key_file = read_key_file(directory)?;
        let index = DecisionIndex::open(&log)?;
        let records = Self {
            directory: directory.to_path_buf(),
            log,
            access,
            site_key,
            retention_days,
            key_file: Mutex::new(key_file),
            index: Mutex::new(index),
        };
        // Brought up to the stream now, so an index that cannot be read
        // refuses the open rather than the first action.
        drop(records.lock_index_caught_up()?);
        Ok(records)
    }

    pub fn log(&self) -> &Arc<SecurityLog> {
        &self.log
    }

    pub fn access(&self) -> &Arc<AccessControl> {
        &self.access
    }

    /// The pseudonym of an operator identifier under this site's key (REC-3).
    pub fn pseudonym(&self, operator: &str) -> Result<OperatorPseudonym, RecordsError> {
        Ok(OperatorPseudonym(self.site_key.pseudonym(operator)?))
    }

    /// Appends a decision and returns its id (REC-1, REC-7).
    pub fn record_decision(&self, input: DecisionInput) -> Result<DecisionId, RecordsError> {
        input
            .answer
            .validate()
            .map_err(RecordsError::InvalidAnswer)?;
        let id = DecisionId::of(&input).map_err(RecordsError::Serialize)?;
        let record = DecisionRecord {
            id,
            held_out: is_held_out(&id),
            decision: input,
        };
        let body = serde_json::to_vec(&record).map_err(RecordsError::Serialize)?;
        let mut index = self.lock_index_caught_up()?;
        let seq = self.append(
            SecurityEventKind::DecisionRecorded,
            DECISION_EVENT,
            id,
            record.decision.time,
            &body,
        )?;
        index.note(id, Stage::Recorded, seq)?;
        Ok(id)
    }

    /// Appends an operator action with the operator replaced by the
    /// pseudonym before anything is sealed (REC-2). A decision takes one
    /// action: one never recorded, or already acted on, is refused
    /// (specs/0144, LCF-2).
    pub fn record_action(&self, input: ActionInput) -> Result<(), RecordsError> {
        let mut index = self.lock_index_caught_up()?;
        match index.standing_of(input.decision)? {
            DecisionStanding::Open => {}
            DecisionStanding::NeverRecorded => {
                return Err(RecordsError::DecisionNeverRecorded(input.decision));
            }
            DecisionStanding::Closed { by } => {
                return Err(RecordsError::DecisionClosed {
                    decision: input.decision,
                    closed_by: by,
                });
            }
        }
        let stage = stage_of_action(&input.action);
        let record = ActionRecord {
            decision: input.decision,
            time: input.time,
            operator: self.pseudonym(&input.operator)?,
            action: input.action,
            comment: input.comment,
        };
        let body = serde_json::to_vec(&record).map_err(RecordsError::Serialize)?;
        let seq = self.append(
            SecurityEventKind::OperatorActionRecorded,
            ACTION_EVENT,
            record.decision,
            record.time,
            &body,
        )?;
        index.note(record.decision, stage, seq)
    }

    /// Appends what the explainer did for a decision (specs/0012, EXP-3).
    pub fn record_explanation(&self, record: ExplanationRecord) -> Result<(), RecordsError> {
        let body = serde_json::to_vec(&record).map_err(RecordsError::Serialize)?;
        let _index = self.lock_index_caught_up()?;
        self.append(
            SecurityEventKind::ExplanationRecorded,
            EXPLANATION_EVENT,
            record.decision,
            record.time,
            &body,
        )?;
        Ok(())
    }

    /// Appends a board's reply (specs/0073, DGW-8). Its id is the digest of the record, which
    /// seals it as a decision's id does.
    pub fn record_board_reply(&self, record: BoardReplyRecord) -> Result<DecisionId, RecordsError> {
        let body = serde_json::to_vec(&record).map_err(RecordsError::Serialize)?;
        let id = DecisionId(anet_trust::Sha256Digest::of_bytes(&body));
        let _index = self.lock_index_caught_up()?;
        self.append(
            SecurityEventKind::BoardReplyRecorded,
            BOARD_REPLY_EVENT,
            id,
            record.time,
            &body,
        )?;
        Ok(id)
    }

    fn append(
        &self,
        kind: SecurityEventKind,
        event_name: &str,
        decision: DecisionId,
        time: DateTime<Utc>,
        body: &[u8],
    ) -> Result<u64, RecordsError> {
        let day = time.date_naive();
        let sealed = {
            let mut key_file = self.lock_key_file();
            let day_key = self
                .day_key_for(&mut key_file, day, true)?
                .ok_or(RecordsError::Seal)?;
            seal(
                &day_key.cipher()?,
                &associated_data(event_name, decision),
                body,
            )?
        };
        let event = SecurityEvent::new(kind, SOURCE)
            .field("decision", decision.to_string())
            .field("at", time.to_rfc3339())
            .field("day", day.to_string())
            .field("sealed", sealed);
        Ok(self.log.record(event)?)
    }

    /// Reads records `from_seq` to `to_seq` inclusive from the live log,
    /// which only serves a chain it found whole, opening every sealed body
    /// whose day key still exists (REC-4, REC-5), for a caller permitted
    /// `ReadDecisionRecords` (specs/0014, ACC-23).
    pub fn read(
        &self,
        session: &Session,
        from_seq: u64,
        to_seq: u64,
    ) -> Result<Vec<ReadRecord>, RecordsError> {
        let permit =
            self.access
                .authorize(session, Action::ReadDecisionRecords, Resource::Engine)?;
        let mut exported = Vec::new();
        self.log.export(&permit, from_seq, to_seq, &mut exported)?;
        let key_file = self.lock_key_file();
        let mut records = Vec::new();
        for line in exported
            .split(|byte| *byte == b'\n')
            .filter(|line| !line.is_empty())
        {
            records.push(self.read_line(&key_file, line)?);
        }
        Ok(records)
    }

    fn read_line(&self, key_file: &KeyFile, line: &[u8]) -> Result<ReadRecord, RecordsError> {
        let value: serde_json::Value =
            serde_json::from_slice(line).map_err(|error| RecordsError::Unreadable {
                seq: 0,
                reason: format!("not a record line: {error}"),
            })?;
        let seq = value
            .get("seq")
            .and_then(serde_json::Value::as_u64)
            .ok_or_else(|| RecordsError::Unreadable {
                seq: 0,
                reason: "a record without a sequence number".to_string(),
            })?;
        let unreadable = |reason: String| RecordsError::Unreadable { seq, reason };
        let event = value
            .get("event")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| unreadable("a record without an event name".to_string()))?
            .to_string();
        if event != DECISION_EVENT
            && event != ACTION_EVENT
            && event != EXPLANATION_EVENT
            && event != BOARD_REPLY_EVENT
        {
            return Ok(ReadRecord::Other { seq, event });
        }
        let field = |name: &str| -> Result<&str, RecordsError> {
            value
                .pointer(&format!("/fields/{name}"))
                .and_then(serde_json::Value::as_str)
                .ok_or_else(|| unreadable(format!("no {name} field")))
        };
        let decision = DecisionId(
            field("decision")?
                .parse()
                .map_err(|_| unreadable("the decision id is not a digest".to_string()))?,
        );
        let time = DateTime::parse_from_rfc3339(field("at")?)
            .map_err(|error| unreadable(format!("the time is not RFC 3339: {error}")))?
            .with_timezone(&Utc);
        let day: NaiveDate = field("day")?
            .parse()
            .map_err(|_| unreadable("the day is not a date".to_string()))?;
        let DayState::Keyed(sealed_day_key) = key_file.state_of(day) else {
            return Ok(ReadRecord::Shredded {
                seq,
                event,
                time,
                decision,
                day,
            });
        };
        let day_key = self.open_day_key(day, sealed_day_key).ok_or_else(|| {
            unreadable("the day key does not open under this site key".to_string())
        })?;
        let body = open(
            &day_key.cipher()?,
            &associated_data(&event, decision),
            field("sealed")?,
        )
        .ok_or_else(|| unreadable("the sealed body does not open".to_string()))?;
        if event == DECISION_EVENT {
            let record: DecisionRecord = serde_json::from_slice(&body)
                .map_err(|error| unreadable(format!("the decision body is malformed: {error}")))?;
            Ok(ReadRecord::Decision {
                seq,
                record: Box::new(record),
            })
        } else if event == BOARD_REPLY_EVENT {
            let record: BoardReplyRecord = serde_json::from_slice(&body).map_err(|error| {
                unreadable(format!("the board reply body is malformed: {error}"))
            })?;
            Ok(ReadRecord::BoardReply {
                seq,
                id: decision,
                record,
            })
        } else if event == ACTION_EVENT {
            let record: ActionRecord = serde_json::from_slice(&body)
                .map_err(|error| unreadable(format!("the action body is malformed: {error}")))?;
            Ok(ReadRecord::Action { seq, record })
        } else {
            let record: ExplanationRecord = serde_json::from_slice(&body).map_err(|error| {
                unreadable(format!("the explanation body is malformed: {error}"))
            })?;
            Ok(ReadRecord::Explanation { seq, record })
        }
    }

    /// Removes a past day's key so its records can never be read again, and
    /// notes it in the stream (REC-6). The day must be before today and
    /// older than the retention period, and the caller permitted
    /// `ShredRecords` (specs/0014, ACC-23).
    pub fn shred_day(
        &self,
        session: &Session,
        day: NaiveDate,
        now: DateTime<Utc>,
    ) -> Result<(), RecordsError> {
        self.access
            .authorize(session, Action::ShredRecords, Resource::Engine)?;
        let today = now.date_naive();
        if day >= today {
            return Err(RecordsError::NotShreddable {
                day,
                reason: "it is today or later",
            });
        }
        let retention_ends = today - chrono::Duration::days(i64::from(self.retention_days));
        if day >= retention_ends {
            return Err(RecordsError::NotShreddable {
                day,
                reason: "it is within the retention period",
            });
        }
        let _index = self.lock_index();
        // Held from the key's removal to the note that its event is
        // recorded, so two callers cannot both find the event owed.
        let mut key_file = self.lock_key_file();
        match key_file.state_of(day) {
            DayState::NeverKeyed => {
                return Err(RecordsError::NotShreddable {
                    day,
                    reason: "it has no key, so it holds no readable records",
                });
            }
            DayState::Shredded(ShredNote::Recorded) => {
                return Err(RecordsError::NotShreddable {
                    day,
                    reason: "it is already shredded",
                });
            }
            DayState::Keyed(_) => {
                let mut without_the_key = key_file.clone();
                without_the_key.days.remove(&day);
                without_the_key.shredded.insert(day, ShredNote::Owed);
                self.replace_key_file(&mut key_file, without_the_key)?;
            }
            // An earlier call removed the key and stopped before its event.
            DayState::Shredded(ShredNote::Owed) => {}
        }
        let event = SecurityEvent::new(SecurityEventKind::RecordsShredded, SOURCE)
            .field("day", day.to_string())
            .field("at", now.to_rfc3339());
        self.log.record(event)?;
        let mut noted = key_file.clone();
        noted.shredded.insert(day, ShredNote::Recorded);
        self.replace_key_file(&mut key_file, noted)
    }

    /// The days that still have a key, oldest first.
    pub fn readable_days(&self) -> Vec<NaiveDate> {
        self.lock_key_file().days.keys().copied().collect()
    }

    fn lock_index(&self) -> std::sync::MutexGuard<'_, DecisionIndex> {
        // An entry that was being written when a thread panicked left the
        // index marked behind, and it is read again from the stream.
        self.index.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn lock_index_caught_up(
        &self,
    ) -> Result<std::sync::MutexGuard<'_, DecisionIndex>, RecordsError> {
        let mut index = self.lock_index();
        index.catch_up(&self.log, &mut |line| {
            let key_file = self.lock_key_file();
            self.stage_of_line(&key_file, line)
        })?;
        Ok(index)
    }

    /// What a stream line did to its decision, read as `read` reads it.
    /// An action in a shredded day can no longer say which it was.
    fn stage_of_line(&self, key_file: &KeyFile, line: &[u8]) -> Result<LineStage, RecordsError> {
        Ok(match self.read_line(key_file, line)? {
            ReadRecord::Decision { seq, record } => Some((record.id, Stage::Recorded, seq)),
            ReadRecord::Action { seq, record } => {
                Some((record.decision, stage_of_action(&record.action), seq))
            }
            ReadRecord::Shredded {
                seq,
                event,
                decision,
                ..
            } if event == DECISION_EVENT => Some((decision, Stage::Recorded, seq)),
            ReadRecord::Shredded {
                seq,
                event,
                decision,
                ..
            } if event == ACTION_EVENT => Some((decision, Stage::ShreddedAction, seq)),
            ReadRecord::Shredded { .. }
            | ReadRecord::Explanation { .. }
            | ReadRecord::BoardReply { .. }
            | ReadRecord::Other { .. } => None,
        })
    }

    fn lock_key_file(&self) -> std::sync::MutexGuard<'_, KeyFile> {
        // The guarded map is replaced whole or not at all, so a thread that
        // panicked while holding it left it consistent.
        self.key_file.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The one way the key file changes: the next file is on disk before
    /// memory holds it, so memory never knows a key that a restart would
    /// not, and never forgets one that a restart would bring back
    /// (specs/0120, LCS-11).
    fn replace_key_file(&self, held: &mut KeyFile, next: KeyFile) -> Result<(), RecordsError> {
        write_key_file(&self.directory, &next)?;
        *held = next;
        Ok(())
    }

    fn day_key_for(
        &self,
        key_file: &mut KeyFile,
        day: NaiveDate,
        create: bool,
    ) -> Result<Option<DayKey>, RecordsError> {
        match key_file.state_of(day) {
            DayState::Keyed(sealed) => {
                return self.open_day_key(day, sealed).map(Some).ok_or_else(|| {
                    RecordsError::KeyFile {
                        path: self.directory.join(KEY_FILE_NAME),
                        reason: format!("the key of {day} does not open under this site key"),
                    }
                });
            }
            // A new key for a shredded day would leave the day's old
            // records unreadable under a key that exists (specs/0120,
            // LCS-13).
            DayState::Shredded(_) if create => return Err(RecordsError::DayShredded { day }),
            DayState::Shredded(_) | DayState::NeverKeyed if !create => return Ok(None),
            DayState::NeverKeyed | DayState::Shredded(_) => {}
        }
        let day_key = DayKey::generate()?;
        let sealed = seal(
            &key_file_key(&self.site_key)?,
            day.to_string().as_bytes(),
            day_key.bytes(),
        )?;
        let mut with_the_key = key_file.clone();
        with_the_key.days.insert(day, sealed);
        self.replace_key_file(key_file, with_the_key)?;
        Ok(Some(day_key))
    }

    fn open_day_key(&self, day: NaiveDate, sealed: &str) -> Option<DayKey> {
        let key = key_file_key(&self.site_key).ok()?;
        let bytes = open(&key, day.to_string().as_bytes(), sealed)?;
        DayKey::from_bytes(&bytes)
    }
}

fn stage_of_action(action: &OperatorAction) -> Stage {
    match action {
        OperatorAction::Confirm => Stage::Confirmed,
        OperatorAction::Dismiss => Stage::Dismissed,
        OperatorAction::Reassign { .. } => Stage::Reassigned,
    }
}

fn is_held_out(id: &DecisionId) -> bool {
    id.0.as_bytes()[31].is_multiple_of(HELD_OUT_ONE_IN)
}

fn associated_data(event: &str, decision: DecisionId) -> Vec<u8> {
    format!("{event}:{decision}").into_bytes()
}

fn read_key_file(directory: &Path) -> Result<KeyFile, RecordsError> {
    let path = directory.join(KEY_FILE_NAME);
    let bytes = std::fs::read(&path).map_err(io_error("read", &path))?;
    let key_file: KeyFile =
        serde_json::from_slice(&bytes).map_err(|error| RecordsError::KeyFile {
            path: path.clone(),
            reason: error.to_string(),
        })?;
    if key_file.v != KEY_FILE_VERSION {
        return Err(RecordsError::KeyFile {
            path,
            reason: format!("version {} is not {KEY_FILE_VERSION}", key_file.v),
        });
    }
    if let Some(day) = key_file
        .shredded
        .keys()
        .find(|day| key_file.days.contains_key(day))
    {
        return Err(RecordsError::KeyFile {
            path,
            reason: format!("the day {day} is both keyed and shredded"),
        });
    }
    Ok(key_file)
}

/// Written whole to a private temporary file, synced and renamed over the
/// old one, so a cut-off write leaves the previous key file in place.
fn write_key_file(directory: &Path, key_file: &KeyFile) -> Result<(), RecordsError> {
    let path = directory.join(KEY_FILE_NAME);
    let temporary = directory.join(format!("{KEY_FILE_NAME}.tmp"));
    let bytes = serde_json::to_vec_pretty(key_file).map_err(RecordsError::Serialize)?;
    let mut file = create_private_file(&temporary)?;
    file.write_all(&bytes)
        .and_then(|()| file.sync_all())
        .map_err(io_error("write", &temporary))?;
    drop(file);
    std::fs::rename(&temporary, &path).map_err(io_error("rename into place", &path))?;
    Ok(())
}

#[cfg(unix)]
fn create_private_file(path: &Path) -> Result<std::fs::File, RecordsError> {
    use std::os::unix::fs::OpenOptionsExt;
    std::fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .mode(0o600)
        .open(path)
        .map_err(io_error("create", path))
}

#[cfg(windows)]
fn create_private_file(path: &Path) -> Result<std::fs::File, RecordsError> {
    let account = anet_trust::windows_security::current_account_sid()
        .map_err(io_error("find the account that will own", path))?;
    if path.exists() {
        std::fs::remove_file(path).map_err(io_error("remove", path))?;
    }
    anet_trust::windows_security::create_new_file_for_accounts(path, &[&account])
        .map_err(io_error("create", path))
}

#[cfg(not(any(unix, windows)))]
fn create_private_file(path: &Path) -> Result<std::fs::File, RecordsError> {
    Err(RecordsError::Io {
        action: "create a private file on an unsupported platform at",
        path: path.to_path_buf(),
        source: std::io::Error::from(std::io::ErrorKind::Unsupported),
    })
}

fn io_error(action: &'static str, path: &Path) -> impl FnOnce(std::io::Error) -> RecordsError {
    let path = path.to_path_buf();
    move |source| RecordsError::Io {
        action,
        path,
        source,
    }
}
