//! What an answer was read from (specs/0170, CNX-5). The service builds it from the calls it
//! ran, never from the model's text.

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// One call to a connection that ran for an answer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Evidence {
    pub connection: String,
    pub tool: String,
    pub arguments: Value,
    #[serde(default)]
    pub sources: Vec<EvidenceSource>,
    /// The digest of the text the model was given.
    pub result_sha256: String,
    /// Whether the connection holds more than the model was given.
    #[serde(default)]
    pub was_cut: bool,
    /// The tables of the conversation (specs/0186) that were read without the
    /// row of totals at their end.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub totals_left_out: Vec<String>,
    /// Whether the call saw the changes this answer had prepared, and not
    /// only what is there.
    #[serde(default)]
    pub sees_prepared_change: bool,
    /// What became of the change the call asked for.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub change: Option<EvidenceOfChange>,
    /// Why the call gave nothing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// The change a call belongs to (specs/0177, CHG-12).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvidenceOfChange {
    /// Its number, where it waits for a yes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub number: Option<u64>,
    /// `waiting`, or `not_kept` where nothing of the call is left.
    pub state: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum EvidenceSource {
    FileLines {
        file: String,
        first_line: usize,
        last_line: usize,
    },
    Query {
        statement: String,
        row_count: usize,
    },
    /// A kind a newer service knows.
    #[serde(other)]
    Unknown,
}
