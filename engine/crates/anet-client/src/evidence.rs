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
    /// Why the call gave nothing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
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
