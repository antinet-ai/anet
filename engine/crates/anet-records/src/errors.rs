use crate::records::DecisionId;
use anet_trust::errors::{AccessError, KeyError, SecurityLogError};
use chrono::NaiveDate;
use std::path::PathBuf;

#[derive(Debug, thiserror::Error)]
pub enum RecordsError {
    #[error(transparent)]
    Log(#[from] SecurityLogError),
    #[error(transparent)]
    Access(#[from] AccessError),
    #[error(transparent)]
    Key(#[from] KeyError),
    #[error("Could not {action} {path}: {source}")]
    Io {
        action: &'static str,
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("The day key file {path} is not usable: {reason}")]
    KeyFile { path: PathBuf, reason: String },
    #[error("Could not seal a record body: the cipher refused")]
    Seal,
    #[error("Record {seq} could not be read: {reason}")]
    Unreadable { seq: u64, reason: String },
    #[error("The day {day} cannot be shredded: {reason}")]
    NotShreddable {
        day: NaiveDate,
        reason: &'static str,
    },
    #[error("The day {day} is shredded, so nothing can be recorded in it")]
    DayShredded { day: NaiveDate },
    #[error("Could not serialise a record: {0}")]
    Serialize(#[source] serde_json::Error),
    #[error("The random number source failed")]
    Random,
    #[error("The decision's answer is not valid: {0}")]
    InvalidAnswer(String),
    #[error("No decision {0} was ever recorded, so it cannot be acted on")]
    DecisionNeverRecorded(DecisionId),
    #[error("Decision {decision} was closed by {closed_by}, so it takes no further action")]
    DecisionClosed {
        decision: DecisionId,
        closed_by: &'static str,
    },
    #[error("The decision index {path} is not usable: {reason}")]
    DecisionIndex { path: PathBuf, reason: String },
}
