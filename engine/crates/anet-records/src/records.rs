//! What a decision record and an action record hold (REC-1, REC-2, REC-7).

use anet_trust::Sha256Digest;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::fmt;

/// What the decision was made on: an alarm at one point of its history, or
/// a window of sensor readings.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case", tag = "kind")]
pub enum InputReference {
    Alarm {
        source: String,
        condition_name: String,
        branch_id: Option<String>,
        /// The index into the alarm record's history of the transition the
        /// decision answered.
        transition_index: u64,
    },
    SensorWindow {
        sensor: String,
        from: DateTime<Utc>,
        to: DateTime<Utc>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Answer {
    pub is_real: bool,
    pub urgency: String,
    pub assignee: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DecisionInput {
    pub time: DateTime<Utc>,
    pub input: InputReference,
    pub model_digest: Sha256Digest,
    pub model_version: u64,
    pub runtime_digest: Sha256Digest,
    pub answer: Answer,
    pub confidence: f64,
    pub threshold: f64,
    pub sent_to_person: bool,
    pub explanation_digest: Option<Sha256Digest>,
}

/// The SHA-256 of the input reference, the model digest and the time, so
/// the same decision gets the same id wherever it is recorded.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct DecisionId(pub Sha256Digest);

impl DecisionId {
    pub(crate) fn of(input: &DecisionInput) -> Result<Self, serde_json::Error> {
        let mut material = serde_json::to_vec(&input.input)?;
        material.extend_from_slice(input.model_digest.as_bytes());
        material.extend_from_slice(input.time.to_rfc3339().as_bytes());
        Ok(Self(Sha256Digest::of_bytes(&material)))
    }
}

impl fmt::Display for DecisionId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.0, formatter)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DecisionRecord {
    pub id: DecisionId,
    pub held_out: bool,
    #[serde(flatten)]
    pub decision: DecisionInput,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case", tag = "action")]
pub enum OperatorAction {
    Confirm,
    Dismiss,
    Reassign { assignee: String },
}

/// What the caller gives: the operator's real identifier, which never
/// reaches a file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ActionInput {
    pub decision: DecisionId,
    pub time: DateTime<Utc>,
    pub operator: String,
    pub action: OperatorAction,
    pub comment: Option<String>,
}

/// HMAC-SHA-256 of the operator identifier under the site's pseudonym key,
/// as 64 hex characters.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct OperatorPseudonym(pub String);

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActionRecord {
    pub decision: DecisionId,
    pub time: DateTime<Utc>,
    pub operator: OperatorPseudonym,
    #[serde(flatten)]
    pub action: OperatorAction,
    pub comment: Option<String>,
}

/// One record as read back from the stream.
#[derive(Debug, Clone, PartialEq)]
pub enum ReadRecord {
    Decision {
        seq: u64,
        record: DecisionRecord,
    },
    Action {
        seq: u64,
        record: ActionRecord,
    },
    /// A record whose day key was shredded: only its plaintext fields remain.
    Shredded {
        seq: u64,
        event: String,
        time: DateTime<Utc>,
        decision: DecisionId,
        day: chrono::NaiveDate,
    },
    /// The log's own records and the shredding notes, by event name.
    Other {
        seq: u64,
        event: String,
    },
}
