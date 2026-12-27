//! What an answer was read from (specs/0170, CNX-5): built from the calls the engine ran, and
//! never from what the model wrote.

use anet_connections::Source;
use anet_trust::Sha256Digest;
use serde::Serialize;
use serde_json::Value;

/// One call that ran for the answer.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Evidence {
    pub connection: String,
    pub tool: String,
    pub arguments: Value,
    /// The file and lines, or the query and its row count.
    pub sources: Vec<Source>,
    /// The digest of the text the model was given.
    pub result_sha256: Sha256Digest,
    /// Whether the connection holds more than the model was given.
    pub was_cut: bool,
    /// The conversation's tables that were read without the row of totals at
    /// their end (specs/0186, TQA-5).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub totals_left_out: Vec<String>,
    /// Whether the call saw the changes this answer had prepared, and not
    /// only what is there (specs/0177, CHG-7).
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub sees_prepared_change: bool,
    /// What became of the change a call asked for (CHG-12).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub change: Option<EvidenceOfChange>,
    /// Why the call gave nothing, which the model was told as well (CNX-12).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// The change a call belongs to when the answer ends.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct EvidenceOfChange {
    /// Its number in `anet changes`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub number: Option<u64>,
    pub state: StateOfChange,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum StateOfChange {
    /// Prepared, and made only if the person says yes.
    Waiting,
    /// Nothing of the call is left to decide on.
    NotKept,
}

impl EvidenceOfChange {
    pub const NOT_KEPT: Self = Self {
        number: None,
        state: StateOfChange::NotKept,
    };

    pub fn waiting(number: u64) -> Self {
        Self {
            number: Some(number),
            state: StateOfChange::Waiting,
        }
    }
}
