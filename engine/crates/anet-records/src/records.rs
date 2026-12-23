//! What a decision record, an action record and an explanation record hold
//! (REC-1, REC-2, REC-7, specs/0012 EXP-3).

use anet_trust::Sha256Digest;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt;

/// What the decision was made on: the task that built the input, the
/// reference the task uses for it (an alarm's identity and transition, a
/// sensor window, a document), and the SHA-256 of the input bytes the
/// model saw, so the record binds the exact input.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InputReference {
    pub task: String,
    pub reference: String,
    pub digest: Sha256Digest,
}

/// What a task answered (specs/0045, DST-8): one label, such as a
/// classifier's class, and the short attributes a task adds to it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Answer {
    pub label: String,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub attributes: BTreeMap<String, String>,
    pub assignee: Option<String>,
}

pub const MAX_LABEL_BYTES: usize = 128;
pub const MAX_ATTRIBUTES: usize = 16;
pub const MAX_ATTRIBUTE_NAME_BYTES: usize = 64;
pub const MAX_ATTRIBUTE_VALUE_BYTES: usize = 256;

impl Answer {
    pub fn labelled(label: impl Into<String>) -> Self {
        Self {
            label: label.into(),
            attributes: BTreeMap::new(),
            assignee: None,
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.label.is_empty() || self.label.len() > MAX_LABEL_BYTES {
            return Err(format!(
                "the label must be 1 to {MAX_LABEL_BYTES} bytes, not {}",
                self.label.len()
            ));
        }
        if self.attributes.len() > MAX_ATTRIBUTES {
            return Err(format!(
                "an answer holds at most {MAX_ATTRIBUTES} attributes, not {}",
                self.attributes.len()
            ));
        }
        for (name, value) in &self.attributes {
            if name.is_empty() || name.len() > MAX_ATTRIBUTE_NAME_BYTES {
                return Err(format!(
                    "the attribute name {name:?} must be 1 to {MAX_ATTRIBUTE_NAME_BYTES} bytes"
                ));
            }
            if value.is_empty() || value.len() > MAX_ATTRIBUTE_VALUE_BYTES {
                return Err(format!(
                    "the attribute {name} must hold 1 to {MAX_ATTRIBUTE_VALUE_BYTES} bytes"
                ));
            }
        }
        Ok(())
    }
}

/// A further model that took part in a decision (specs/0034, VDE-3).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelReference {
    pub digest: Sha256Digest,
    pub version: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DecisionInput {
    pub time: DateTime<Utc>,
    pub input: InputReference,
    pub model_digest: Sha256Digest,
    pub model_version: u64,
    /// The other models of a workflow, after the one above (VDE-5).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub further_models: Vec<ModelReference>,
    pub runtime_digest: Sha256Digest,
    pub answer: Answer,
    /// None when the model gives no score, such as a yes or no answer.
    pub confidence: Option<f64>,
    /// None when no single threshold decided the case (VDE-5).
    pub threshold: Option<f64>,
    pub sent_to_person: bool,
    /// The request ID a bound program sent with the request that made this
    /// decision (specs/0118, PCC-10), so its caller's record can be joined.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub caller_request_id: Option<String>,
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

/// What the explainer did for a decision sent to a person: the text's
/// digest, or the error when no text could be written (EXP-3).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case", tag = "outcome")]
pub enum ExplanationOutcome {
    Written { text_digest: Sha256Digest },
    Failed { error: String },
}

/// How an explanation's text was generated, so the same text can be
/// produced again from the same input (specs/0063, REP-2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct GenerationFacts {
    /// The seed of the sampler.
    pub seed: u32,
    /// Whether any of the prompt came from a cached prefix.
    pub cached_prefix_used: bool,
    /// Whether tokens were drafted and verified, not only decoded.
    pub speculation_used: bool,
    /// How the model's cache was stored while the text was computed
    /// (specs/0173, KVC-12). Absent in records written before, and where no
    /// text was computed or the model's device keeps a cache of its own.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_precision: Option<anet_trust::CachePrecision>,
}

/// An explanation record: which model wrote the explanation for which
/// decision, and what came of it. The text itself is never stored.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExplanationRecord {
    pub decision: DecisionId,
    pub time: DateTime<Utc>,
    pub explainer_digest: Sha256Digest,
    pub explainer_version: u64,
    /// Absent in records written before specs/0063.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub generation: Option<GenerationFacts>,
    #[serde(flatten)]
    pub outcome: ExplanationOutcome,
}

/// A reply a board plugged in over USB gave through the device gateway (specs/0073, DGW-8): which
/// model on which board, and how the reply went. The message and the reply are never recorded.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BoardReplyRecord {
    pub time: DateTime<Utc>,
    pub model_name: String,
    pub model_version: u64,
    pub model_digest: Sha256Digest,
    pub target: String,
    pub kernels: String,
    pub prompt_tokens: u32,
    pub reply_tokens: u32,
    pub tokens_per_second: f64,
    pub context_used: u32,
    pub context_size: u32,
    /// Why the reply ended, as the board says: end of turn, reply token limit, full context or
    /// stop request.
    pub end: String,
}

/// One record as read back from the stream.
#[derive(Debug, Clone, PartialEq)]
pub enum ReadRecord {
    /// Boxed, since a decision's answer makes it much larger than the
    /// other records.
    Decision {
        seq: u64,
        record: Box<DecisionRecord>,
    },
    Action {
        seq: u64,
        record: ActionRecord,
    },
    Explanation {
        seq: u64,
        record: ExplanationRecord,
    },
    BoardReply {
        seq: u64,
        id: DecisionId,
        record: BoardReplyRecord,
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
